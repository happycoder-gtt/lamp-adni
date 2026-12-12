#!/usr/bin/env python3
"""pool_dose.py - Thí nghiệm ĐL4 (notes/24 §5.2): giảm số ca TRAIN của một pattern (mặc định IGC) rồi so pool với HGB gộp
trên người của pattern đó ở test. Kèm đối chứng late fusion (notes/24 §5.3).

Mỗi (seed, fold, mức k): train_k = train bỏ bớt người pattern đích cho còn k người (tập con lồng nhau, hoán vị tất định
theo (seed, fold)); FoldPreprocessor, HGB gộp (cấu hình 'best' của kết quả chính, KHÔNG tune lại) và pool đều fit trên
train_k; dự đoán toàn bộ test của fold.
Đầu ra <out>/k<mức>/<mô hình>/seed<s>/fold<f>_preds.csv (định dạng run_baselines.py); mô hình: hgb, pool_size,
pool_global, pool_w1, latefusion. <out>/k<mức>/_done/seed<s>_fold<f>.json ghi sau cùng (chạy tiếp được).

  python p2/_tools/pool_dose.py --jobs 2
"""
import argparse, json, os, sys, time, zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
K = ['CN', 'MCI', 'AD']
MODELS = ('hgb', 'pool_size', 'pool_global', 'pool_w1', 'latefusion')


def subsample(tr, co, pattern, k, seed, fold):
    """Giữ k người của pattern đích trong train (k=None: giữ hết). Lồng nhau: k nhỏ là tập con của k lớn."""
    tgt = sorted(r for r in tr if co.at[r, 'pattern'] == pattern)
    if k is None or k >= len(tgt):
        return list(tr), len(tgt)
    rng = np.random.default_rng(zlib.crc32(f'dose|{pattern}|{seed}|{fold}'.encode()))
    keep = set(np.asarray(tgt)[rng.permutation(len(tgt))[:k]].tolist())
    return [r for r in tr if co.at[r, 'pattern'] != pattern or r in keep], k


def late_fusion(pool, X, R, Z):
    """Trung bình xác suất các chuyên gia có mặt; không có chuyên gia nào -> prior pi(y|z)."""
    import poolcore as pc
    n = len(Z); S = np.zeros((n, pool.K)); cnt = np.zeros(n)
    for j, m in enumerate(pool.mods):
        s = R[:, j] == 1
        if pool.experts[m] is None or s.sum() == 0:
            continue
        S[s] += pc._proba_full(pool.experts[m], np.hstack([X[m][s], Z[s]]), pool.K); cnt[s] += 1
    P = pc._proba_full(pool.prior_free, Z, pool.K)
    ok = cnt > 0
    P[ok] = S[ok] / cnt[ok, None]
    return np.log(np.clip(P, 1e-12, 1))


def task(t):
    wdir, splits, runs, out, seed, fold, snp_dir, meds, pattern, k, nthreads = t
    os.environ['OMP_NUM_THREADS'] = str(nthreads)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(nthreads)
    except ImportError:
        pass
    from p2data import P2Data, FoldPreprocessor, MODS
    from run_baselines import make
    import poolcore as pc
    lvl = 'full' if k is None else str(k)
    done = f'{out}/k{lvl}/_done/seed{seed}_fold{fold}.json'
    if os.path.exists(done):
        return f'k{lvl} s{seed} f{fold}: đã có'
    t0 = time.time()
    data = P2Data(wdir, meds_variant=meds)
    co = data.co
    fd = data.folds(splits, seed)[fold]
    if snp_dir:
        data.set_snp(snp_dir, seed, fold, splits)
    te = fd['test']
    tr, n_kept = subsample(fd['train'], co, pattern, k, seed, fold)
    assert not (set(tr) & set(te)) and set(tr) <= set(fd['train'])
    fp = FoldPreprocessor(data, require_all=True).fit(tr)
    ytr, yte = data.y.loc[tr].values, data.y.loc[te].values
    res = {}
    # HGB gộp: cấu hình đã chọn ở kết quả chính
    best = json.load(open(f'{runs}/hgb/seed{seed}/fold{fold}_config.json'))['best']
    feat = lambda r: fp.concat(r, with_mask=True, nan_missing=True)[0]   # noqa: E731
    clf = make('hgb', best, seed).fit(feat(tr), ytr)
    res['hgb'] = np.log(np.clip(clf.predict_proba(feat(te)), 1e-12, 1))
    # pool
    def arrays(rids):
        X, M = fp.transform(rids)
        return X, np.asarray(M, int), fp.covariates(rids)[0]
    Xtr, Rtr, Ztr = arrays(tr); Xte, Rte, Zte = arrays(te)
    pool = pc.fit_pool(Xtr, Rtr, Ztr, ytr, MODS, seed=seed, n_classes=len(K))
    res['pool_size'] = pc.predict_logp(pool, Xte, Rte, Zte, 'size', 'pattern')
    res['pool_global'] = pc.predict_logp(pool, Xte, Rte, Zte, 'global', 'pattern')
    res['pool_w1'] = pc.predict_logp(pool, Xte, Rte, Zte, 'w1', 'pattern')
    res['latefusion'] = late_fusion(pool, Xte, Rte, Zte)
    for m in MODELS:
        d = f'{out}/k{lvl}/{m}/seed{seed}'; os.makedirs(d, exist_ok=True)
        df = pd.DataFrame({'RID': te, 'fold': fold, 'seed': seed, 'pattern': co.loc[te, 'pattern'].values, 'y': yte})
        for j, c in enumerate(K):
            df[f'logit_{c}'] = res[m][:, j]
        for j, c in enumerate(K):
            df[f'p_{c}'] = np.exp(res[m][:, j])
        df.to_csv(f'{d}/fold{fold}_preds.csv', index=False)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    json.dump(dict(seed=seed, fold=fold, level=lvl, pattern=pattern, n_target_train=int(n_kept), n_train=len(tr),
                   n_test=len(te), hgb_best=best, weights_global=np.round(pool.weights['global'][0], 4).tolist(),
                   seconds=round(time.time() - t0, 1)), open(done, 'w'), indent=1)
    return f'k{lvl} s{seed} f{fold}: n_{pattern}_train={n_kept} {time.time() - t0:.0f}s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180')
    ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--runs', default='p2/v2/runs/meds_none')
    ap.add_argument('--out', default='p2/v2/pool/dose')
    ap.add_argument('--snp-dir', default='p2/v2/snp_pcs')
    ap.add_argument('--meds', default='none')
    ap.add_argument('--pattern', default='IGC')
    ap.add_argument('--levels', nargs='+', default=['full', '200', '100', '50', '25'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--max-tasks', type=int, default=None, help='chỉ chạy N task chưa xong đầu tiên (chạy theo đợt)')
    a = ap.parse_args()
    nthreads = max(1, (os.cpu_count() or 1) // max(1, a.jobs))
    tasks = [(a.wdir, a.splits, a.runs, a.out, s, f, a.snp_dir, a.meds, a.pattern, None if l == 'full' else int(l), nthreads)
             for l in a.levels for s in a.seeds for f in a.folds]
    todo = [t for t in tasks if not os.path.exists(
        f"{a.out}/k{'full' if t[9] is None else t[9]}/_done/seed{t[4]}_fold{t[5]}.json")]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} task đã xong', flush=True)
    todo = todo[:a.max_tasks] if a.max_tasks else todo
    if a.jobs <= 1:
        for t in todo:
            print(task(t), flush=True)
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=a.jobs, mp_context=mp.get_context('spawn')) as ex:
            for msg in ex.map(task, todo):
                print(msg, flush=True)


if __name__ == '__main__':
    main()

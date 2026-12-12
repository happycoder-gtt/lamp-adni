#!/usr/bin/env python3
"""pool_hgb.py - Pool log-tuyến tính neo prior trên chuyên gia HGB từng modality (notes/19-21), giao thức P2 v2.

Mỗi (seed, fold): fit pool trên RID TRAIN của fold (val không dùng - bảo thủ so với HGB gộp, vốn dùng val để tune),
dự đoán test tự nhiên và mọi kịch bản P3 (p3sim.py, cùng mặt nạ với p3_tab.py). Thiết kế cố định ở notes/21 §2.
Chuyên gia KHÔNG tune, KHÔNG class_weight (cần xác suất đúng thang để làm bằng chứng).

Đầu ra <out>/<biến thể>/seed<s>/ (cùng định dạng run_baselines.py / p3_tab.py):
  fold<f>_preds.csv  RID, fold, seed, pattern, y, logit_*, p_*
       pool_size (CHÍNH: w theo |O|, prior theo pattern) | pool_global | pool_w1 | pool_size_free (prior không mặt nạ)
       pool_size_bal (pool_size chia prior biên - quyết định cân bằng lớp, để so macro-F1 với mô hình class_weight)
  fold<f>_p3.csv     RID, scen, sim, y, r_new, p_*
       pool_size (prior tự nhiên theo pattern mới) | pool_size_free | pool_size_em50 (CHÍNH cho MĐ0) | pool_size_em0
       pool_size_oracle (prior đích từ NHÃN test - cận trên, không phải phương pháp)
<out>/pool_size/seed<s>/fold<f>_check.json: trọng số, prior nguồn theo pattern, thời gian (ghi sau cùng = xong).
Chỉ ghi số liệu tổng hợp ra màn hình.

  python p2/_tools/pool_hgb.py --jobs 2                       (máy cục bộ)
  python p2/_tools/pool_hgb.py --jobs 12                      (Colab)
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
K = ['CN', 'MCI', 'AD']
NAT = ('pool_size', 'pool_global', 'pool_w1', 'pool_size_free', 'pool_size_bal')
P3V = ('pool_size', 'pool_size_free', 'pool_size_em50', 'pool_size_em0', 'pool_size_oracle')
KAPPA = 50.0


def _limit_threads(n):
    os.environ['OMP_NUM_THREADS'] = str(n)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except ImportError:
        pass


def _save(path, df, L):
    P = np.exp(L)
    for j, k in enumerate(K):
        df[f'logit_{k}'] = L[:, j]
    for j, k in enumerate(K):
        df[f'p_{k}'] = P[:, j]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def oracle_prior(logp, R, y, src_prior, log_marg):
    """Cận trên: thay prior nguồn theo pattern bằng tần suất lớp (làm trơn +1) của CHÍNH các dòng đích."""
    import poolcore as pc
    out = logp.copy()
    keys = np.array([tuple(r) for r in R])
    for key in {tuple(k) for k in keys}:
        s = (keys == np.array(key)).all(1)
        c = np.bincount(y[s], minlength=len(K)) + 1.0
        out[s] = pc.norm_log(logp[s] - src_prior.get(key, log_marg) + np.log(c / c.sum()))
    return out


def task(t):
    wdir, splits, out, seed, fold, snp_dir, meds, nthreads = t
    _limit_threads(nthreads)
    from p2data import P2Data, FoldPreprocessor, MODS
    from sklearn.metrics import roc_auc_score
    import poolcore as pc
    import p3sim
    done = f'{out}/pool_size/seed{seed}/fold{fold}_check.json'
    if os.path.exists(done):
        return f'pool s{seed} f{fold}: đã có'
    t0 = time.time()
    data = P2Data(wdir, meds_variant=meds)
    co = data.co
    fd = data.folds(splits, seed)[fold]
    if snp_dir:
        data.set_snp(snp_dir, seed, fold, splits)
    tr, va, te = fd['train'], fd['val'], fd['test']
    assert not (set(tr) & set(te)) and not (set(va) & set(te)) and not (set(tr) & set(va))
    fp = FoldPreprocessor(data, require_all=True).fit(tr)                 # mọi thống kê chỉ từ train

    def arrays(rids):
        X, M = fp.transform(rids)
        return X, np.asarray(M, int), fp.covariates(rids)[0]
    Xtr, Rtr, Ztr = arrays(tr)
    ytr = data.y.loc[tr].values
    pool = pc.fit_pool(Xtr, Rtr, Ztr, ytr, MODS, seed=seed, n_classes=len(K))

    # (i) test tự nhiên
    Xte, Rte, Zte = arrays(te)
    yte = data.y.loc[te].values
    nat = {'pool_size': pc.predict_logp(pool, Xte, Rte, Zte, 'size', 'pattern'),
           'pool_global': pc.predict_logp(pool, Xte, Rte, Zte, 'global', 'pattern'),
           'pool_w1': pc.predict_logp(pool, Xte, Rte, Zte, 'w1', 'pattern'),
           'pool_size_free': pc.predict_logp(pool, Xte, Rte, Zte, 'size', 'free')}
    nat['pool_size_bal'] = pc.norm_log(nat['pool_size'] - pool.log_marg)
    for v in NAT:
        df = pd.DataFrame({'RID': te, 'fold': fold, 'seed': seed, 'pattern': co.loc[te, 'pattern'].values, 'y': yte})
        _save(f'{out}/{v}/seed{seed}/fold{fold}_preds.csv', df, nat[v])

    # (ii) P3: người IGCB của test; che = đặt bit R về 0 (giá trị x của modality bị che không được dùng)
    pop = sorted(r for r in te if co.at[r, 'pattern'] == 'IGCB')
    Xp, Rp, Zp = arrays(pop)
    yp = data.y.loc[pop].values
    ptau = data.raw['B'].loc[pop, 'B__PTAU'].values.astype(float)
    n_ptau_nan = int((~np.isfinite(ptau)).sum())          # p-tau vắng (ngoài khoảng đo): điền trung vị quần thể P3
    ptau = np.where(np.isfinite(ptau), ptau, np.nanmedian(ptau))   # => z = 0 trong kịch bản mnar_x (ghi ở notes/22)
    pos = {r: i for i, r in enumerate(pop)}
    rows = {v: [] for v in P3V}
    for scen, sim, target, dropped in p3sim.all_masks(pop, yp, ptau, seed, fold):
        Rn = Rp.copy()
        for m in target:
            Rn[[pos[r] for r in dropped], MODS.index(m)] = 0
        lp = pc.predict_logp(pool, Xp, Rn, Zp, 'size', 'pattern')
        res = {'pool_size': lp,
               'pool_size_free': pc.predict_logp(pool, Xp, Rn, Zp, 'size', 'free'),
               'pool_size_em50': pc.em_prior_shift(lp, Rn, pool.src_prior, pool.log_marg, kappa=KAPPA)[0],
               'pool_size_em0': pc.em_prior_shift(lp, Rn, pool.src_prior, pool.log_marg, kappa=0.0)[0],
               'pool_size_oracle': oracle_prior(lp, Rn, yp, pool.src_prior, pool.log_marg)}
        r_new = [''.join(map(str, r)) for r in Rn]
        for v in P3V:
            df = pd.DataFrame({'RID': pop, 'scen': scen, 'sim': sim, 'y': yp, 'r_new': r_new})
            for j, k in enumerate(K):
                df[f'p_{k}'] = np.exp(res[v][:, j])
            rows[v].append(df)
    for v in P3V:
        os.makedirs(f'{out}/{v}/seed{seed}', exist_ok=True)
        pd.concat(rows[v]).to_csv(f'{out}/{v}/seed{seed}/fold{fold}_p3.csv', index=False, float_format='%.8g')

    ev = np.array([co.at[r, 'pattern'] != 'none' for r in te])
    check = dict(seed=seed, fold=fold, n_train=len(tr), n_test=len(te), n_pop=len(pop), n_ptau_nan=n_ptau_nan, mods=MODS,
                 n_feat={m: int(Xtr[m].shape[1]) for m in MODS},
                 expert_fitted={m: pool.experts[m] is not None for m in MODS},
                 weights={v: np.round(pool.weights[v], 4).tolist() for v in pc.WEIGHT_VARIANTS},
                 log_marg=pool.log_marg.tolist(),
                 src_prior={''.join(map(str, k)): v.tolist() for k, v in pool.src_prior.items()},
                 auc_test={v: float(roc_auc_score(yte[ev], np.exp(nat[v][ev]), multi_class='ovr', labels=[0, 1, 2]))
                           for v in NAT},
                 kappa=KAPPA, hgb_kw=pc.HGB_KW, seconds=round(time.time() - t0, 1), threads=nthreads)
    json.dump(check, open(done, 'w'), indent=1)                           # ghi SAU CÙNG: có file này = xong
    return (f"pool s{seed} f{fold}: AUC size {check['auc_test']['pool_size']:.4f} w1 {check['auc_test']['pool_w1']:.4f} "
            f"n_pop={len(pop)} {check['seconds']:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180')
    ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--out', default='p2/v2/pool/runs')
    ap.add_argument('--snp-dir', default='p2/v2/snp_pcs')
    ap.add_argument('--meds', default='none')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    nthreads = max(1, (os.cpu_count() or 1) // max(1, a.jobs))
    tasks = [(a.wdir, a.splits, a.out, s, f, a.snp_dir, a.meds, nthreads) for s in a.seeds for f in a.folds]
    if a.jobs <= 1:
        for t in tasks:
            print(task(t), flush=True)
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=a.jobs, mp_context=mp.get_context('spawn')) as ex:
            for msg in ex.map(task, tasks):
                print(msg, flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""p3_tab.py - Chạy lại HGB / MLP-họ (mlp_mask, moddrop, mlp_c3) với CẤU HÌNH ĐÃ CHỌN của kết quả chính,
lưu (i) logits val cho hiệu chỉnh (notes/12 §4) và (ii) dự đoán P3 trên người IGCB ở fold test bị che mô phỏng
(notes/12 §8). Không tune lại.

Đầu vào: kết quả chính <runs>/<model>/seed*/fold*_config.json (trường 'best') và fold*_preds.csv (để kiểm hồi quy).
Đầu ra (<out>/<model>/seed<s>/):
  fold<f>_val.csv    RID, pattern, y, logit_*, p_*        (val)
  fold<f>_test.csv   như trên cho test không che          (kiểm hồi quy với kết quả chính)
  fold<f>_p3.csv     RID, scen, sim, y, p_*                (quần thể IGCB của test, mọi kịch bản P3)
  fold<f>_check.json max|Δp| và ΔAUC so với preds chính, tỷ lệ che thực tế
Chạy tiếp được (bỏ qua task đã có fold<f>_check.json). Song song: --jobs N, mỗi tiến trình nproc//N luồng.

  python p2/_tools/p3_tab.py --models hgb --jobs 2 --folds 0                                   (máy cục bộ)
  python p2/_tools/p3_tab.py --models hgb mlp_mask moddrop mlp_c3 --jobs 12                     (Colab)
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TAB = ('hgb',)
NET = ('mlp_mask', 'moddrop', 'mlp_c3')
K = ['CN', 'MCI', 'AD']


def _limit_threads(n):
    os.environ['OMP_NUM_THREADS'] = str(n)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except ImportError:
        pass


def _frame(rids, co, y, L, P, **extra):
    df = pd.DataFrame({'RID': rids, **extra, 'pattern': co.loc[rids, 'pattern'].values, 'y': y})
    for j, k in enumerate(K):
        df[f'logit_{k}'] = L[:, j]; df[f'p_{k}'] = P[:, j]
    return df


def task(t):
    model, wdir, splits, runs, out, seed, fold, snp_dir, meds, nthreads = t
    _limit_threads(nthreads)
    from p2data import P2Data, FoldPreprocessor, MODS
    from sklearn.metrics import roc_auc_score
    import p3sim
    d = f'{out}/{model}/seed{seed}'
    if os.path.exists(f'{d}/fold{fold}_check.json'):
        return f'{model} s{seed} f{fold}: đã có'
    t0 = time.time()
    cfgf = f'{runs}/{model}/seed{seed}/fold{fold}_config.json'
    best = json.load(open(cfgf))['best']
    data = P2Data(wdir, meds_variant=meds)
    co = data.co
    fd = data.folds(splits, seed)[fold]
    if snp_dir:
        data.set_snp(snp_dir, seed, fold, splits)
    if model in TAB:                       # y như run_baselines.py
        from run_baselines import make
        tr, va, te = fd['train'], fd['val'], fd['test']
        fp = FoldPreprocessor(data, require_all=True).fit(tr)
        feat = lambda r: fp.concat(r, with_mask=True, nan_missing=True)[0]   # noqa: E731
        Xtr = feat(tr)
        clf = make(model, best, seed).fit(Xtr, data.y.loc[tr].values)

        def predict(rids):
            P = clf.predict_proba(feat(rids))
            return np.log(np.clip(P, 1e-12, 1)), P
    else:                                  # y như run_mlp.py
        import torch
        torch.set_num_threads(nthreads)
        from run_mlp import train_one, predict as mlp_predict
        keep = lambda rs: [r for r in rs if co.at[r, 'pattern'] != 'none']   # noqa: E731
        tr, va, te = keep(fd['train']), keep(fd['val']), keep(fd['test'])
        fp = FoldPreprocessor(data).fit(tr)
        def tf(r):
            X, M = fp.transform(r)
            return [X[m] for m in MODS], M
        (Xtr, Mtr), (Xva, Mva) = tf(tr), tf(va)
        net, _ = train_one(model, best, Xtr, Mtr, data.y.loc[tr].values, Xva, Mva, data.y.loc[va].values, seed)

        def predict(rids):
            X, M = tf(rids)
            return mlp_predict(net, X, M)
    assert not (set(tr) & set(te)) and not (set(va) & set(te))
    os.makedirs(d, exist_ok=True)
    # (i) val + test không che
    Lv, Pv = predict(va)
    _frame(va, co, data.y.loc[va].values, Lv, Pv, fold=fold, seed=seed).to_csv(f'{d}/fold{fold}_val.csv', index=False)
    Lt, Pt = predict(te)
    _frame(te, co, data.y.loc[te].values, Lt, Pt, fold=fold, seed=seed).to_csv(f'{d}/fold{fold}_test.csv', index=False)
    old = pd.read_csv(f'{runs}/{model}/seed{seed}/fold{fold}_preds.csv').set_index('RID').loc[te]
    Po = old[[f'p_{k}' for k in K]].values
    yt = data.y.loc[te].values
    check = dict(model=model, seed=seed, fold=fold, best=best, max_abs_dp=float(np.abs(Pt - Po).max()),
                 auc_new=float(roc_auc_score(yt, Pt, multi_class='ovr')),
                 auc_old=float(roc_auc_score(yt, Po, multi_class='ovr')))
    # (ii) P3: quần thể IGCB của test; che bằng cách đặt mask = 0 rồi đi lại đường thiếu tự nhiên
    pop = [r for r in te if co.at[r, 'pattern'] == 'IGCB']
    ptau = data.raw['B'].loc[pop, 'B__PTAU'].values.astype(float)
    # 11/12/2026: p-tau vắng ở vài người IGCB (0-6 người/fold) -> điền trung vị quần thể P3 (z = 0 trong mnar_x);
    # y hệt pool_hgb.py để mặt nạ P3 trùng nhau. Bản trước: _incoming/p3_tab_v1_before_ptaufix.py
    ptau = np.where(np.isfinite(ptau), ptau, np.nanmedian(ptau))
    masks = p3sim.all_masks(pop, data.y.loc[pop].values, ptau, seed, fold)
    mask0 = data.mask.copy()
    rows, rates = [], {}
    for scen, sim, target, dropped in masks:
        data.mask = mask0.copy()
        for m in target:
            data.mask.loc[list(dropped), m] = 0
        rids_s = sorted(pop)
        _, P = predict(rids_s)
        df = pd.DataFrame({'RID': rids_s, 'scen': scen, 'sim': sim, 'y': data.y.loc[rids_s].values})
        for j, k in enumerate(K):
            df[f'p_{k}'] = P[:, j]
        rows.append(df)
        rates[f'{scen}|{sim}'] = round(len(dropped) / len(pop), 4)
    data.mask = mask0
    pd.concat(rows).to_csv(f'{d}/fold{fold}_p3.csv', index=False)
    check.update(n_pop=len(pop), drop_rate=rates, seconds=round(time.time() - t0, 1), threads=nthreads)
    json.dump(check, open(f'{d}/fold{fold}_check.json', 'w'), indent=1)   # ghi SAU CÙNG: có file này = xong
    return (f"{model} s{seed} f{fold}: max|Δp|={check['max_abs_dp']:.2e} AUC {check['auc_old']:.4f}->"
            f"{check['auc_new']:.4f} n_pop={len(pop)} {check['seconds']:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180')
    ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--runs', default='p2/v2/runs/meds_none')
    ap.add_argument('--out', default='p2/v2/p3/runs')
    ap.add_argument('--snp-dir', default='p2/v2/snp_pcs')
    ap.add_argument('--meds', default='none')
    ap.add_argument('--models', nargs='+', default=['hgb', 'mlp_mask', 'moddrop', 'mlp_c3'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args()
    nthreads = max(1, (os.cpu_count() or 1) // max(1, a.jobs))
    tasks = [(m, a.wdir, a.splits, a.runs, a.out, s, f, a.snp_dir, a.meds, nthreads)
             for m in a.models for s in a.seeds for f in a.folds]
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

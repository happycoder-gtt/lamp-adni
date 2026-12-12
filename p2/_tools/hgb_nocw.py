#!/usr/bin/env python3
"""hgb_nocw.py - Baseline R2 (notes/31): HGB gộp y như run_baselines.py (đặc trưng NaN + mặt nạ, lưới 12 cấu hình,
chọn theo AUC val, fit trên train) nhưng KHÔNG class_weight. Chạy tiếp được theo từng cấu hình (--budget giây).
Đầu ra <out>/hgb_nocw/seed<s>/fold<f>_preds.csv, fold<f>_config.json (có = xong), fold<f>_tune.json (bộ đệm).

  python p2/_tools/hgb_nocw.py --budget 150
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.ensemble import HistGradientBoostingClassifier
from p2data import P2Data, FoldPreprocessor
from run_baselines import HGB_GRID, auc

K = ['CN', 'MCI', 'AD']


def make(cfg, seed):
    return HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                                          l2_regularization=1.0, random_state=seed, **cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180'); ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--out', default='p2/v2/pool/baselines'); ap.add_argument('--snp-dir', default='p2/v2/snp_pcs')
    ap.add_argument('--meds', default='none')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2]); ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--budget', type=float, default=1e9)
    a = ap.parse_args()
    t0 = time.time(); last = 15.0
    data = P2Data(a.wdir, meds_variant=a.meds); co = data.co
    for s in a.seeds:
        for fd in data.folds(a.splits, s):
            f = fd['fold']
            if f not in a.folds:
                continue
            d = f'{a.out}/hgb_nocw/seed{s}'; os.makedirs(d, exist_ok=True)
            if os.path.exists(f'{d}/fold{f}_config.json'):
                continue
            data.set_snp(a.snp_dir, s, f, a.splits)
            tr, va, te = fd['train'], fd['val'], fd['test']
            assert not (set(tr) & set(te)) and not (set(va) & set(te))
            fp = FoldPreprocessor(data, require_all=True).fit(tr)
            feat = lambda r: fp.concat(r, with_mask=True, nan_missing=True)[0]   # noqa: E731
            Xtr, Xva, ytr, yva = feat(tr), feat(va), data.y.loc[tr].values, data.y.loc[va].values
            tf = f'{d}/fold{f}_tune.json'
            sc = json.load(open(tf)) if os.path.exists(tf) else {}
            for i, cfg in enumerate(HGB_GRID):
                if str(i) in sc:
                    continue
                if time.time() - t0 + 1.5 * last > a.budget:
                    print(f'hết ngân sách tại s{s} f{f} cấu hình {i}', flush=True); return
                t1 = time.time()
                sc[str(i)] = float(auc(yva, make(cfg, s).fit(Xtr, ytr).predict_proba(Xva)))
                last = time.time() - t1
                json.dump(sc, open(tf, 'w'))
            if time.time() - t0 + 1.5 * last > a.budget:
                print(f'hết ngân sách trước lần fit cuối s{s} f{f}', flush=True); return
            best_i = int(np.argmax([sc[str(i)] for i in range(len(HGB_GRID))]))
            clf = make(HGB_GRID[best_i], s).fit(Xtr, ytr)
            Pte = clf.predict_proba(feat(te)); L = np.log(np.clip(Pte, 1e-12, 1))
            df = pd.DataFrame({'RID': te, 'fold': f, 'seed': s, 'pattern': co.loc[te, 'pattern'].values, 'y': data.y.loc[te].values})
            for j, k in enumerate(K):
                df[f'logit_{k}'] = L[:, j]; df[f'p_{k}'] = Pte[:, j]
            df.to_csv(f'{d}/fold{f}_preds.csv', index=False)
            json.dump(dict(model='hgb_nocw', seed=s, fold=f, best=HGB_GRID[best_i], val_auc=sc[str(best_i)], grid=HGB_GRID),
                      open(f'{d}/fold{f}_config.json', 'w'), indent=1)
            print(f'hgb_nocw s{s} f{f}: best {HGB_GRID[best_i]} val {sc[str(best_i)]:.4f} ({time.time() - t0:.0f}s)', flush=True)
    print('XONG', flush=True)


if __name__ == '__main__':
    main()

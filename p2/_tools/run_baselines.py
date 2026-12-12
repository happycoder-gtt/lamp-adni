#!/usr/bin/env python3
"""run_baselines.py - Baseline P2 nhẹ (sklearn), 5 fold x seed.

Mô hình:
  demo_lr        logistic tuổi/giới/học vấn (sàn kế hoạch), không tune
  phase_demo_lr  logistic phase + tuổi/giới/học vấn (sàn shortcut), không tune
  cc_lr          complete-case logistic: train/val/test chỉ trên RID pattern IGCB; tune C
  hgb            HistGradientBoosting, modality vắng = NaN + mask; tune 12 cấu hình
  avail_lr       logistic trên mọi RID: khối 0 khi vắng + mask (biến thể tuyến tính của "mask trực tiếp"); tune C
Tune: chọn trên val (AUC macro OvR), mô hình cuối = cấu hình tốt nhất fit trên train (không gộp val).
class_weight='balanced' cho mọi mô hình. Đầu ra: <out>/<model>/seed<k>/preds.csv, config.json; <out>/<model>/report.csv
"""
import argparse, json, os, sys, time, itertools
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2data import P2Data, FoldPreprocessor, MODS
from evalp2 import report, boot_ci

LR_GRID = [dict(C=c) for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)]
HGB_GRID = [dict(learning_rate=lr, max_leaf_nodes=ml, min_samples_leaf=msl)
            for lr, ml, msl in itertools.product((0.03, 0.1), (7, 15, 31), (20, 50))]


def make(model, cfg, seed):
    if model == 'hgb':
        return HistGradientBoostingClassifier(max_iter=500, early_stopping=True, validation_fraction=0.15,
                                              n_iter_no_change=20, l2_regularization=1.0,
                                              class_weight='balanced', random_state=seed, **cfg)
    return LogisticRegression(max_iter=5000, class_weight='balanced', **cfg)


def features(model, fp, rids):
    if model == 'demo_lr':
        return fp.covariates(rids)[0]
    if model == 'phase_demo_lr':
        return fp.covariates(rids, phase=True)[0]
    if model == 'hgb':
        return fp.concat(rids, with_mask=True, nan_missing=True)[0]
    return fp.concat(rids, with_mask=(model == 'avail_lr'))[0]


def auc(y, P):
    return roc_auc_score(y, P, multi_class='ovr', labels=[0, 1, 2])


def run(model, data, splits, seeds, out, report_only=False, only_folds=None, snp_dir=None):
    grid = {'hgb': HGB_GRID, 'cc_lr': LR_GRID, 'avail_lr': LR_GRID}.get(model, [dict(C=1.0)])
    co = data.co
    for seed in ([] if report_only else seeds):
        t0, rows, log = time.time(), [], []
        d = f'{out}/{model}/seed{seed}'; os.makedirs(d, exist_ok=True)
        for fd in data.folds(splits, seed):
            if only_folds is not None and fd['fold'] not in only_folds:
                continue
            tr, va, te = fd['train'], fd['val'], fd['test']
            if snp_dir:
                data.set_snp(snp_dir, seed, fd['fold'], splits)
            if model == 'cc_lr':
                keep = set(co.index[co.pattern == 'IGCB'])
                tr, va, te = [r for r in tr if r in keep], [r for r in va if r in keep], [r for r in te if r in keep]
            assert not (set(tr) & set(te)) and not (set(va) & set(te))
            fp = FoldPreprocessor(data, require_all=model not in ('demo_lr', 'phase_demo_lr')).fit(tr)  # chỉ train
            Xtr, Xva, Xte = (features(model, fp, r) for r in (tr, va, te))
            ytr, yva, yte = (data.y.loc[r].values for r in (tr, va, te))
            scores = []
            for cfg in grid:
                clf = make(model, cfg, seed).fit(Xtr, ytr)
                scores.append(auc(yva, clf.predict_proba(Xva)) if len(grid) > 1 else np.nan)
            best = grid[int(np.nanargmax(scores))] if len(grid) > 1 else grid[0]
            clf = make(model, best, seed).fit(Xtr, ytr)
            Pte = clf.predict_proba(Xte)
            L = clf.decision_function(Xte) if hasattr(clf, 'decision_function') and model != 'hgb' \
                else np.log(np.clip(Pte, 1e-12, 1))
            df = pd.DataFrame({'RID': te, 'fold': fd['fold'], 'seed': seed, 'pattern': co.loc[te, 'pattern'].values,
                               'y': yte})
            for j, k in enumerate(['CN', 'MCI', 'AD']):
                df[f'logit_{k}'] = L[:, j]; df[f'p_{k}'] = Pte[:, j]
            df.to_csv(f'{d}/fold{fd["fold"]}_preds.csv', index=False)
            rows.append(df)
            log.append(dict(fold=fd['fold'], best=best, val_auc=float(np.nanmax(scores)) if len(grid) > 1 else None,
                            n_train=len(tr), n_val=len(va), n_test=len(te), n_feat=Xtr.shape[1],
                            dropped_cols={m: fp.dropped[m] for m in MODS}))
        for lg in log:
            json.dump(dict(model=model, seed=seed, grid=grid, meds_variant=data.meds_variant, cohort=data.wdir,
                           **lg), open(f'{d}/fold{lg["fold"]}_config.json', 'w'), indent=1, default=str)
        print(f'{model} seed{seed} done in {time.time() - t0:.0f}s', flush=True)
    if not report_only:
        return
    parts = []
    for s in seeds:  # gộp preds từ file từng fold (chạy được theo từng fold)
        fs = [f'{out}/{model}/seed{s}/fold{f}_preds.csv' for f in range(5)]
        missing = [f for f in fs if not os.path.exists(f)]
        assert not missing, f'Thiếu fold: {missing}'
        p = pd.concat(pd.read_csv(f) for f in fs)
        p.to_csv(f'{out}/{model}/seed{s}/preds.csv', index=False)
        parts.append(p)
    preds = pd.concat(parts)
    if model != 'cc_lr':
        assert all(len(p) == len(data.co) and p.RID.is_unique for p in parts), 'OOF không phủ đủ cohort'
    else:
        n_cc = int((data.co.pattern == 'IGCB').sum())
        assert all(len(p) == n_cc and p.RID.is_unique for p in parts), 'OOF complete-case thiếu'
    rep = report(preds)
    lo, hi = boot_ci(preds, 'auc', n_boot=500)
    rep.loc['ALL', 'auc_ci_lo'], rep.loc['ALL', 'auc_ci_hi'] = lo, hi
    rep.to_csv(f'{out}/{model}/report.csv')
    print(rep.round(3).to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180')
    ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--out', default='p2/v2/runs')
    ap.add_argument('--models', nargs='+', default=['demo_lr', 'phase_demo_lr', 'cc_lr', 'avail_lr', 'hgb'])
    ap.add_argument('--meds', default='noAD')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=None)
    ap.add_argument('--snp-dir', default=None, help='thư mục make_snp_pcs.py (bắt buộc khi cohort v2)')
    ap.add_argument('--report-only', action='store_true', help='chỉ gộp preds của --seeds và in report')
    a = ap.parse_args()
    data = P2Data(a.wdir, meds_variant=a.meds)
    out = f'{a.out}/meds_{a.meds}'
    for m in a.models:
        run(m, data, a.splits, a.seeds, out, report_only=a.report_only, only_folds=a.folds, snp_dir=a.snp_dir)


if __name__ == '__main__':
    main()

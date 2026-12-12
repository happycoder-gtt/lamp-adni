"""evalp2.py - Chỉ số theo pattern cho preds.csv P2 (kế hoạch 3.6, 7.1).

preds.csv: RID, fold, seed, pattern, y, logit_CN, logit_MCI, logit_AD, p_CN, p_MCI, p_AD
Báo cáo: mỗi seed gộp OOF -> chỉ số; trình bày mean ± std qua seed. Pattern n < 30 gộp 'other'.
CI: bootstrap theo RID trên chỉ số trung bình 3 seed.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

P = ['p_CN', 'p_MCI', 'p_AD']


def ece(probs, y, n_bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


def metrics(df):
    Pm, y = df[P].values, df.y.values
    out = dict(n=len(df), bacc=balanced_accuracy_score(y, Pm.argmax(1)),
               f1=f1_score(y, Pm.argmax(1), average='macro', labels=[0, 1, 2], zero_division=0),
               ece=ece(Pm, y))
    out['auc'] = roc_auc_score(y, Pm, multi_class='ovr', average='macro', labels=[0, 1, 2]) \
        if len(set(y)) == 3 else np.nan
    return pd.Series(out)


def group_patterns(preds, min_n=30):
    n = preds.drop_duplicates('RID').pattern.value_counts()
    small = set(n[n < min_n].index)
    return preds.assign(pgroup=preds.pattern.where(~preds.pattern.isin(small), 'other(<30)'))


def eval_population(preds):
    """Tập đánh giá P2: RID có >= 1 modality (bỏ pattern 'none', 8 RID ở w180) - như nhau cho mọi mô hình."""
    return preds[preds.pattern != 'none']


def report(preds, min_n=30):
    preds = group_patterns(eval_population(preds), min_n)
    rows = []
    for s, ps in preds.groupby('seed'):
        r = ps.groupby('pgroup')[['y'] + P].apply(metrics)
        r.loc['ALL'] = metrics(ps)
        rows.append(r.assign(seed=s))
    allr = pd.concat(rows).reset_index().rename(columns={'index': 'pgroup'})
    agg = allr.groupby('pgroup').agg(n=('n', 'first'), **{f'{k}_{f}': (k, f) for k in ['bacc', 'f1', 'auc', 'ece']
                                                         for f in ['mean', 'std']})
    return agg


def boot_ci(preds, metric='auc', n_boot=1000, seed=0):
    """CI 95% bootstrap theo RID cho chỉ số trung bình qua seed (toàn bộ preds)."""
    rng = np.random.default_rng(seed)
    preds = eval_population(preds)
    wide ={s: ps.set_index('RID').sort_index() for s, ps in preds.groupby('seed')}
    rids = next(iter(wide.values())).index.values
    vals = []
    for _ in range(n_boot):
        idx = rng.choice(rids, len(rids), replace=True)
        vals.append(np.mean([metrics(w.loc[idx])[metric] for w in wide.values()]))
    return np.percentile(vals, [2.5, 97.5])


if __name__ == '__main__':
    # Gộp seed*/fold*_preds.csv của một mô hình -> seed*/preds.csv + report.csv
    # python evalp2.py <runs/meds_none/flexmoe_IGCB> [--seeds 0 1 2]
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    a = ap.parse_args()
    parts = []
    for s in a.seeds:
        fs = [f'{a.model_dir}/seed{s}/fold{f}_preds.csv' for f in range(5)]
        miss = [f for f in fs if not os.path.exists(f)]
        assert not miss, f'Thiếu: {miss}'
        p = pd.concat(pd.read_csv(f) for f in fs)
        assert p.RID.is_unique, 'RID lặp giữa các fold'
        p.to_csv(f'{a.model_dir}/seed{s}/preds.csv', index=False)
        parts.append(p)
    preds = pd.concat(parts)
    rep = report(preds)
    lo, hi = boot_ci(preds, 'auc', n_boot=500)
    rep.loc['ALL', 'auc_ci_lo'], rep.loc['ALL', 'auc_ci_hi'] = lo, hi
    rep.to_csv(f'{a.model_dir}/report.csv')
    print(rep.round(3).to_string())

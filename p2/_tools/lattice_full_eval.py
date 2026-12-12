#!/usr/bin/env python3
"""lattice_full_eval.py - Numbers for the paper's main tables (LAMP = full lattice, pool_lattice_full.py).

  --part cv     Table II: natural missingness, 5-fold CV x 3 seeds; paired bootstrap over participants and
                Nadeau-Bengio corrected t-test over the 15 folds.
  --part p3     Table III: simulated masking on participants with all four modalities.
  --part phase  Phase shift (train ADNI1/GO/2, test ADNI3) and ablation (Table IV).
Paired comparisons on the same participants, 2,000 bootstrap resamples (seed 0), 95% percentile CI.
Prints aggregate numbers only.

  python p2/_tools/lattice_full_eval.py --part cv
"""
import argparse, glob, os, sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paired  # noqa: E402
from paired import P, aligned, paired_diff  # noqa: E402
from pool_lattice_eval import load  # noqa: E402


def nll_boot(prob, y, idx):
    lp = np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1))
    return -lp[idx].mean(1)


paired.METRIC['nll'] = nll_boot
pd.set_option('display.width', 220)


def groups(df):
    pat = df.drop_duplicates('RID').set_index('RID').pattern
    return {'all': pat.index, '>=1 missing': pat.index[pat != 'IGCB'],
            'no I and no B': pat.index[~pat.str.contains('I') & ~pat.str.contains('B')]}


def fold_aucs(d):
    out = {}
    for f in sorted(glob.glob(d + '/seed*/fold*_preds.csv')):
        x = pd.read_csv(f)
        x = x[x.pattern != 'none']
        out[(int(x.seed.iloc[0]), int(x.fold.iloc[0]))] = roc_auc_score(x.y, x[P].values, multi_class='ovr', labels=[0, 1, 2])
    return pd.Series(out)


def nadeau_bengio(d, test_frac=0.20, train_frac=0.68):
    k = len(d)
    t = d.mean() / np.sqrt((1 / k + test_frac / train_frac) * d.var(ddof=1))
    return t, 2 * stats.t.sf(abs(t), k - 1)


def cv(a):
    S, F = a.seeds, a.folds
    paths = {'LAMP': f'{a.pool}/lattice_full/lattice_full', 'LAMP + joint GBDT': f'{a.pool}/lattice_full/lattice_full_J',
             'two-level': f'{a.pool}/lattice/lattice', 'first-order pool': f'{a.pool}/lattice/pool_global',
             'GBDT fixed config': f'{a.pool}/lattice/joint_fixed', 'late fusion': f'{a.pool}/dose/kfull/latefusion',
             'GBDT tuned, no cw': f'{a.pool}/baselines/hgb_nocw', 'GBDT tuned, cw': f'{a.main}/hgb',
             'MLP with masks': f'{a.main}/mlp_mask', 'demographics only': f'{a.main}/demo_lr'}
    M = {k: load(v, S, F) for k, v in paths.items()}
    M = {k: v for k, v in M.items() if v is not None}
    G = groups(M['LAMP'])
    rows = []
    for g, keys in G.items():
        al = aligned(M, np.sort(np.asarray(keys)))
        for m in M:
            rows.append(dict(group=g, n=len(keys), model=m, auc=paired.point(al[m], 'auc'), nll=paired.point(al[m], 'nll'),
                             ece=paired.point(al[m], 'ece')))
    t = pd.DataFrame(rows)
    print('== Table II: metrics (seed-averaged)')
    print(t.pivot(index='model', columns='group', values='auc').round(4).to_string())
    print(t[t.group == 'all'].set_index('model')[['nll', 'ece']].round(4).to_string())
    cmp_ = []
    for g, keys in G.items():
        al = aligned(M, np.sort(np.asarray(keys)))
        for B in ('first-order pool', 'two-level', 'GBDT tuned, no cw', 'GBDT tuned, cw', 'MLP with masks'):
            if B in M:
                for met in ('auc', 'nll'):
                    r = paired_diff(al['LAMP'], al[B], met, a.n_boot)
                    cmp_.append(dict(group=g, comparison=f'LAMP - {B}', metric=met, diff=r['diff'], lo=r['lo'], hi=r['hi']))
    cmp_ = pd.DataFrame(cmp_)
    print('\n== Paired differences [95% CI]'); print(cmp_.round(4).to_string(index=False))
    L = fold_aucs(paths['LAMP'])
    for B in ('first-order pool', 'two-level', 'GBDT tuned, no cw'):
        d = (L - fold_aucs(paths[B])).values
        tt, p = nadeau_bengio(d)
        print(f'LAMP - {B}: {int((d > 0).sum())}/{len(d)} folds positive, {d.mean():+.4f} +/- {d.std(ddof=1):.4f}, '
              f'Nadeau-Bengio t = {tt:.2f}, p = {p:.3f}')
    t.to_csv(f'{a.out}/table2_metrics.csv', index=False); cmp_.to_csv(f'{a.out}/table2_paired.csv', index=False)


def p3(a):
    S, F = a.seeds, a.folds
    paths = {'LAMP': f'{a.pool}/lattice_full/lattice_full', 'first-order pool': f'{a.pool}/lattice_full/pool_global',
             'two-level': f'{a.pool}/lattice/lattice', 'GBDT': f'{a.p3tab}/hgb'}
    M = {k: load(v, S, F, 'p3') for k, v in paths.items()}
    rids = np.sort(np.array(sorted(set.intersection(*[set(v.RID) for v in M.values()]))))

    def lst(df, sc):
        out = []
        for _, h in df[df.scen == sc].groupby(['seed', 'sim']):
            h = h.set_index('RID').loc[rids]
            out.append((h[P].values.astype(float), h.y.values.astype(int)))
        return out
    SC = ['base', 'mcar_I_0.3', 'mcar_I_0.7', 'mcar_B_0.7', 'mcar_BG_0.7', 'mnary_B_0.5_b2', 'mnarx_B_0.5_b2']
    t = pd.DataFrame([dict(scenario=sc, model=m, auc=paired.point(lst(df, sc), 'auc'), nll=paired.point(lst(df, sc), 'nll'))
                      for sc in SC for m, df in M.items()])
    print(f'== Table III (n = {len(rids)})')
    print(t.pivot(index='scenario', columns='model', values='auc').loc[SC].round(4).to_string())
    print(t.pivot(index='scenario', columns='model', values='nll').loc[SC].round(4).to_string())
    cmp_ = pd.DataFrame([dict(scenario=sc, comparison=f'LAMP - {B}', metric=met,
                              **{k: v for k, v in paired_diff(lst(M['LAMP'], sc), lst(M[B], sc), met, a.n_boot).items()
                                 if k in ('diff', 'lo', 'hi')})
                         for sc in ['base', 'mcar_I_0.7', 'mcar_B_0.7', 'mnary_B_0.5_b2']
                         for B, met in (('first-order pool', 'nll'), ('GBDT', 'auc'), ('two-level', 'nll'))])
    print(cmp_.round(4).to_string(index=False))
    t.to_csv(f'{a.out}/table3_metrics.csv', index=False); cmp_.to_csv(f'{a.out}/table3_paired.csv', index=False)


def phase(a):
    S, F = a.seeds, [0]
    paths = {'LAMP': f'{a.pool}/lattice_full_phase/lattice_full', 'LAMP + joint GBDT': f'{a.pool}/lattice_full_phase/lattice_full_J',
             'two-level': f'{a.pool}/lattice_phase/lattice', 'first-order pool': f'{a.pool}/lattice_phase/pool_global',
             'GBDT fixed config': f'{a.pool}/lattice_phase/joint_fixed'}
    M = {k: load(v, S, F) for k, v in paths.items()}
    M = {k: v for k, v in M.items() if v is not None}
    G = groups(M['LAMP']); G.pop('no I and no B')
    G['IGCB'] = M['LAMP'].drop_duplicates('RID').set_index('RID').pipe(lambda d: d.index[d.pattern == 'IGCB'])
    for g, keys in G.items():
        al = aligned(M, np.sort(np.asarray(keys)))
        print(f'== Phase shift, {g} (n = {len(keys)})')
        print('  AUC', {m: round(paired.point(al[m], 'auc'), 4) for m in M})
        print('  NLL', {m: round(paired.point(al[m], 'nll'), 4) for m in M})
        for B in ('first-order pool', 'two-level', 'GBDT fixed config'):
            for met in ('auc', 'nll'):
                r = paired_diff(al['LAMP'], al[B], met, a.n_boot)
                print(f"  LAMP - {B} {met}: {r['diff']:+.4f} [{r['lo']:+.4f}; {r['hi']:+.4f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', default='p2/v2/pool')
    ap.add_argument('--main', default='p2/v2/runs/meds_none')
    ap.add_argument('--p3tab', default='p2/v2/p3/runs')
    ap.add_argument('--out', default='p2/v2/pool')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--part', choices=['cv', 'p3', 'phase'], required=True)
    a = ap.parse_args()
    {'cv': cv, 'p3': p3, 'phase': phase}[a.part](a)


if __name__ == '__main__':
    main()

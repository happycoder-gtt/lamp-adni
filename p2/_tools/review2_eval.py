#!/usr/bin/env python3
"""review2_eval.py - Aggregate numbers for the second round of review-driven analyses (notes/43).

  --part ts      cross-fitted temperature scaling of every model (T for fold f fitted on the test predictions of the
                 other folds of the same seed); reduced-feature models also with one temperature per pattern
  --part stack   unconstrained stacking baselines vs LAMP
  --part p3h     CSF masked depending on hippocampal volume
  --part oracle  ADNI3: prior adjusted with the true ADNI3 class rates (Saerens et al.); per-class AUC
Prints aggregate numbers only.
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paired  # noqa: E402
from paired import P, aligned, paired_diff  # noqa: E402
from pool_lattice_eval import load  # noqa: E402
from lattice_full_eval import nll_boot  # noqa: E402

paired.METRIC['nll'] = nll_boot
pd.set_option('display.width', 250)


def _T(lp, y):
    f = lambda t: -np.mean((lp / t - np.log(np.exp(lp / t).sum(1, keepdims=True)))[np.arange(len(y)), y])
    return minimize_scalar(f, bounds=(0.2, 5.0), method='bounded').x


def _apply(lp, t):
    q = np.exp(lp / t); return q / q.sum(1, keepdims=True)


def temp_scale(df, by_pattern=False, min_n=30):
    """Cross-fitted temperature scaling. Returns (scaled copy, mean T)."""
    out = []; Ts = []
    for s, g in df.groupby('seed'):
        for f in sorted(g.fold.unique()):
            fit, app = g[g.fold != f], g[g.fold == f].copy()
            lpf = np.log(np.clip(fit[P].values.astype(float), 1e-12, 1)); yf = fit.y.values.astype(int)
            lpa = np.log(np.clip(app[P].values.astype(float), 1e-12, 1))
            t = _T(lpf, yf); Ts.append(t)
            q = _apply(lpa, t)
            if by_pattern:
                for pat in app.pattern.unique():
                    mf = (fit.pattern == pat).values
                    if mf.sum() >= min_n:
                        ma = (app.pattern == pat).values
                        q[ma] = _apply(lpa[ma], _T(lpf[mf], yf[mf]))
            app[P] = q; out.append(app)
    return pd.concat(out), float(np.mean(Ts))


def ts(a):
    S, F = a.seeds, a.folds
    paths = {'LAMP': f'{a.pool}/lattice_full/lattice_full', 'first-order pool': f'{a.pool}/lattice/pool_global',
             'GBDT tuned': f'{a.pool}/baselines/hgb_nocw', 'GBDT tuned, cw': f'{a.main}/hgb', 'GBDT fixed': f'{a.pool}/lattice/joint_fixed',
             'GBDT mod. dropout': f'{a.rev}/gbdt_mdrop', 'reduced-feature': f'{a.rev}/rfm', 'pattern submodels': f'{a.rev}/psub',
             'latent Gaussian PoE': f'{a.gpoe}/gpoe', 'Flex-MoE': f'{a.main}/flexmoe_IGCB_minmax', 'MLP with masks': f'{a.main}/mlp_mask',
             'late fusion': f'{a.pool}/dose/kfull/latefusion', 'stack_lr': f'{a.rev2}/stack_lr', 'stack_free': f'{a.rev2}/stack_free'}
    M = {k: load(v, S, F) for k, v in paths.items()}
    M = {k: v for k, v in M.items() if v is not None}
    keys = np.sort(M['LAMP'].RID.unique())
    T = {}; Mt = {}
    for k, df in M.items():
        Mt[k + ' +TS'], T[k] = temp_scale(df)
    Mt['reduced-feature +TS/pattern'], _ = temp_scale(M['reduced-feature'], by_pattern=True)
    al = aligned({**M, **Mt}, keys)
    rows = []
    for k in M:
        rows.append(dict(model=k, T=T[k], auc=paired.point(al[k], 'auc'), nll=paired.point(al[k], 'nll'), ece=paired.point(al[k], 'ece'),
                         auc_ts=paired.point(al[k + ' +TS'], 'auc'), nll_ts=paired.point(al[k + ' +TS'], 'nll'),
                         ece_ts=paired.point(al[k + ' +TS'], 'ece')))
    k = 'reduced-feature +TS/pattern'
    rows.append(dict(model=k, auc_ts=paired.point(al[k], 'auc'), nll_ts=paired.point(al[k], 'nll'), ece_ts=paired.point(al[k], 'ece')))
    print(f'== Cross-fitted temperature scaling (n = {len(keys)})'); print(pd.DataFrame(rows).round(4).to_string(index=False))
    cmp_ = []
    for B in a.cmp or ('reduced-feature +TS', 'reduced-feature +TS/pattern', 'GBDT mod. dropout +TS', 'GBDT fixed +TS', 'GBDT tuned +TS',
                       'latent Gaussian PoE +TS', 'first-order pool +TS'):
        for A in ('LAMP', 'LAMP +TS'):
            for met in ('nll', 'ece'):
                r = paired_diff(al[A], al[B], met, a.n_boot)
                cmp_.append(dict(comparison=f'{A} - {B}', metric=met, diff=r['diff'], lo=r['lo'], hi=r['hi']))
    print(pd.DataFrame(cmp_).round(4).to_string(index=False))


def stack(a):
    S, F = a.seeds, a.folds
    M = {'LAMP': load(f'{a.pool}/lattice_full/lattice_full', S, F), 'stack_free': load(f'{a.rev2}/stack_free', S, F),
         'stack_lr': load(f'{a.rev2}/stack_lr', S, F)}
    keys = np.sort(M['LAMP'].RID.unique()); al = aligned(M, keys)
    print(pd.DataFrame([dict(model=k, **{m: paired.point(al[k], m) for m in ('auc', 'nll', 'ece', 'f1')}) for k in M]).round(4).to_string(index=False))
    print(pd.DataFrame([dict(comparison=f'LAMP - {B}', metric=m, **{k: v for k, v in paired_diff(al['LAMP'], al[B], m, a.n_boot).items()
                                                                   if k in ('diff', 'lo', 'hi')})
                        for B in ('stack_free', 'stack_lr') for m in ('auc', 'nll')]).round(4).to_string(index=False))


def p3h(a):
    S, F = a.seeds, a.folds
    M = {k: load(f'{a.rev2}/{k}', S, F, 'p3h') for k in ('lamp', 'fo_fit', 'lamp_priorfree', 'gbdt_mdrop')}
    rids = np.sort(np.array(sorted(set.intersection(*[set(v.RID) for v in M.values()]))))

    def lst(df):
        return [(h.set_index('RID').loc[rids][P].values.astype(float), h.set_index('RID').loc[rids].y.values.astype(int))
                for _, h in df.groupby(['seed', 'sim'])]
    L = {k: lst(v) for k, v in M.items()}
    print(f'== CSF masked depending on hippocampal volume (n = {len(rids)})')
    print(pd.DataFrame([dict(model=k, auc=paired.point(v, 'auc'), nll=paired.point(v, 'nll')) for k, v in L.items()]).round(4).to_string(index=False))
    print(pd.DataFrame([dict(comparison=f'lamp - {B}', metric=m, **{k: v for k, v in paired_diff(L['lamp'], L[B], m, a.n_boot).items()
                                                                   if k in ('diff', 'lo', 'hi')})
                        for B in ('gbdt_mdrop', 'fo_fit', 'lamp_priorfree') for m in ('auc', 'nll')]).round(4).to_string(index=False))


def oracle(a):
    S = a.seeds
    paths = {'LAMP': f'{a.pool}/lattice_full_phase/lattice_full', 'first-order pool': f'{a.pool}/lattice_phase/pool_global',
             'GBDT fixed': f'{a.pool}/lattice_phase/joint_fixed', 'GBDT mod. dropout': f'{a.rev_phase}/gbdt_mdrop',
             'latent Gaussian PoE': f'{a.gpoe_phase}/gpoe', 'LAMP, prior without mask': f'{a.rev_phase}/lamp_priorfree'}
    M = {k: load(v, S, [0]) for k, v in paths.items()}
    M = {k: v for k, v in M.items() if v is not None}
    keys = np.sort(M['LAMP'].RID.unique())
    y = M['LAMP'].drop_duplicates('RID').set_index('RID').y.loc[keys].values.astype(int)
    pte = np.bincount(y, minlength=3) / len(y); ptr = np.array(a.train_rates)
    print('ADNI3 class rates', np.round(pte, 4), 'training class rates', ptr, 'n =', len(keys))
    Mo = {}
    for k, df in M.items():
        d = df.copy(); q = d[P].values.astype(float) * (pte / ptr)[None, :]; d[P] = q / q.sum(1, keepdims=True); Mo[k + ' +oracle prior'] = d
    al = aligned({**M, **Mo}, keys)
    rows = []
    for k in al:
        pc_auc = np.mean([[roc_auc_score((yy == c).astype(int), p[:, c]) for c in range(3)] for p, yy in al[k]], 0)
        rows.append(dict(model=k, auc=paired.point(al[k], 'auc'), nll=paired.point(al[k], 'nll'), ece=paired.point(al[k], 'ece'),
                         auc_CN=pc_auc[0], auc_MCI=pc_auc[1], auc_AD=pc_auc[2]))
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    r = paired_diff(al['LAMP +oracle prior'], al['LAMP'], 'nll', a.n_boot)
    print('NLL LAMP oracle - LAMP: %.4f [%.4f; %.4f]' % (r['diff'], r['lo'], r['hi']))
    for B in ('GBDT mod. dropout +oracle prior', 'latent Gaussian PoE +oracle prior'):
        for m in ('auc', 'nll'):
            r = paired_diff(al['LAMP +oracle prior'], al[B], m, a.n_boot)
            print(f'LAMP +oracle - {B} {m}: %.4f [%.4f; %.4f]' % (r['diff'], r['lo'], r['hi']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', default='p2/v2/pool'); ap.add_argument('--rev', default='p2/v2/pool/review')
    ap.add_argument('--rev2', default='p2/v2/pool/review2'); ap.add_argument('--rev-phase', default='p2/v2/pool/review_phase')
    ap.add_argument('--gpoe', default='p2/v2/pool/gpoe'); ap.add_argument('--gpoe-phase', default='p2/v2/pool/gpoe_phase')
    ap.add_argument('--main', default='p2/v2/runs/meds_none')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2]); ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--n-boot', type=int, default=2000); ap.add_argument('--cmp', nargs='+', default=None)
    ap.add_argument('--train-rates', nargs=3, type=float, default=[0.3020, 0.5007, 0.1973])
    ap.add_argument('--part', choices=['ts', 'stack', 'p3h', 'oracle'], required=True)
    a = ap.parse_args()
    {'ts': ts, 'stack': stack, 'p3h': p3h, 'oracle': oracle}[a.part](a)


if __name__ == '__main__':
    main()

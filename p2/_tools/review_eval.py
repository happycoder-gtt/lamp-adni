#!/usr/bin/env python3
"""review_eval.py - Aggregate numbers for the analyses added in response to pre-submission review (notes/39).

  --part cv        natural missingness: new baselines / ablations vs LAMP, ECE and macro-F1, lambda sensitivity
  --part weights   mean and SD of the learned weights over folds; smallest predicted probability
  --part identity  labeled gain NLL(PoE) - NLL(fitted first-order) vs the KL term, with --rev pointing at a CV or phase run
  --part p3        simulated masking: modality-dropout GBDT and reduced-feature models vs LAMP
  --part phase     phase shift (test ADNI3): same models, plus constant-predictor reference
Paired bootstrap over participants (2,000 resamples), 95% percentile CI. Prints aggregate numbers only.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paired  # noqa: E402
from paired import P, aligned, paired_diff  # noqa: E402
from pool_lattice_eval import load  # noqa: E402
from lattice_full_eval import nll_boot, groups  # noqa: E402

paired.METRIC['nll'] = nll_boot
pd.set_option('display.width', 250)
REV = ['lamp_re', 'lamp_priorfree', 'lamp_priorw', 'lamp_lam0', 'lamp_lam1', 'lamp_lam100', 'lamp_lam1000',
       'fo_w1', 'fo_fit', 'gbdt_mdrop', 'rfm', 'psub']


def table(M, G, n_boot, base='LAMP', cmp_models=(), mets=('auc', 'nll', 'ece', 'f1')):
    rows, cmp_ = [], []
    for g, keys in G.items():
        al = aligned(M, np.sort(np.asarray(keys)))
        y = al[base][0][1]; pr = np.bincount(y, minlength=3) / len(y)
        print(f'[{g}] n = {len(keys)}; NLL of the constant predictor with the true class rates = {-(pr[pr > 0] * np.log(pr[pr > 0])).sum():.4f}')
        for m in M:
            rows.append(dict(group=g, model=m, **{k: paired.point(al[m], k) for k in mets}))
        for B in cmp_models:
            if B in M:
                for met in ('auc', 'nll'):
                    r = paired_diff(al[base], al[B], met, n_boot)
                    cmp_.append(dict(group=g, comparison=f'{base} - {B}', metric=met, diff=r['diff'], lo=r['lo'], hi=r['hi']))
    t = pd.DataFrame(rows)
    for k in mets:
        print(f'== {k}'); print(t.pivot(index='model', columns='group', values=k).round(4).to_string())
    if cmp_:
        print('== Paired differences [95% CI]'); print(pd.DataFrame(cmp_).round(4).to_string(index=False))
    return t


def cv(a):
    S, F = a.seeds, a.folds
    paths = {'LAMP': f'{a.pool}/lattice_full/lattice_full', 'first-order pool': f'{a.pool}/lattice/pool_global',
             'GBDT fixed config': f'{a.pool}/lattice/joint_fixed', 'GBDT tuned, no cw': f'{a.pool}/baselines/hgb_nocw',
             'GBDT tuned, cw': f'{a.main}/hgb', 'late fusion': f'{a.pool}/dose/kfull/latefusion',
             'MLP with masks': f'{a.main}/mlp_mask', 'demographics only': f'{a.main}/demo_lr'}
    paths.update({v: f'{a.rev}/{v}' for v in REV})
    paths.update({'Flex-MoE': f'{a.main}/flexmoe_IGCB_minmax', 'latent Gaussian PoE': f'{a.gpoe}/gpoe'})
    M = {k: load(v, S, F) for k, v in paths.items()}
    print('thiếu:', [k for k, v in M.items() if v is None])
    M = {k: v for k, v in M.items() if v is not None}
    t = table(M, groups(M['LAMP']), a.n_boot,
              cmp_models=a.cmp or ('lamp_priorfree', 'gbdt_mdrop', 'rfm', 'psub', 'demographics only', 'GBDT fixed config'))
    t.to_csv(f'{a.rev}/review_cv_metrics.csv', index=False)


def weights(a):
    J = [json.load(open(f)) for f in sorted(glob.glob(f'{a.pool}/lattice_full/_done/seed*_fold*.json'))]
    names = J[0]['names']
    th = np.array([j['theta']['lattice_full'] for j in J])
    print(f'== LAMP weights over {len(J)} folds (mean, SD, min, max)')
    print(pd.DataFrame(dict(mean=th.mean(0), sd=th.std(0, ddof=1), min=th.min(0), max=th.max(0)), index=names).round(3).to_string())
    print('sum of the single-modality weights: mean %.3f, SD %.3f' % (th[:, :4].sum(1).mean(), th[:, :4].sum(1).std(ddof=1)))
    cover = np.array([[all(c in nm for c in m) for nm in names] for m in 'IGCB'], float)   # experts that use modality m
    tot = th @ cover.T
    print('total weight of all experts that use a modality (mean, SD):',
          {m: (round(tot[:, i].mean(), 3), round(tot[:, i].std(ddof=1), 3)) for i, m in enumerate('IGCB')})
    R = [json.load(open(f)) for f in sorted(glob.glob(f'{a.rev}/_done/seed*_fold*.json'))]
    if R:
        print(f'== review runs: {len(R)} folds; max |dtheta| vs stored = {max(r["max_dtheta_vs_stored"] or 0 for r in R):.2e}')
        for v in R[0]['theta']:
            x = np.array([r['theta'][v][:len(names)] for r in R])
            print(f'{v:16s} singles {np.round(x[:, :4].mean(0), 3)}  sum of higher-order weights {x[:, 4:].sum(1).mean():.3f}'
                  + (f'  prior weight {np.mean([r["theta"][v][-1] for r in R]):.3f}' if v == 'lamp_priorw' else ''))
        print('first-order fitted weights (mean):', np.round(np.mean([r['theta_fo'] for r in R], 0), 3))
        print('smallest predicted probability:', {v: float(min(r['min_prob'][v] for r in R)) for v in R[0]['min_prob']})


def identity(a):
    S, F = a.seeds, a.folds
    A, B = load(f'{a.rev}/fo_w1', S, F), load(f'{a.rev}/fo_fit', S, F)
    keys = np.sort(A.RID.unique())
    al = aligned({'w1': A, 'fit': B}, keys)
    pat = A.drop_duplicates('RID').set_index('RID').pattern.loc[keys].values
    g = np.zeros(len(keys)); k = np.zeros(len(keys))
    for (pw, y), (pf, _) in zip(al['w1'], al['fit']):
        i = np.arange(len(y)); pw = np.clip(pw, 1e-12, 1); pf = np.clip(pf, 1e-12, 1)
        g += (np.log(pf[i, y]) - np.log(pw[i, y])) / len(al['w1'])          # labeled gain per person
        k += (pf * (np.log(pf) - np.log(pw))).sum(1) / len(al['w1'])        # KL(q_fit || q_PoE), needs no labels
    rng = np.random.default_rng(0)

    def ci(v):
        b = v[rng.integers(0, len(v), (a.n_boot, len(v)))].mean(1)
        return f'{v.mean():+.4f} [{np.percentile(b, 2.5):+.4f}; {np.percentile(b, 97.5):+.4f}]'
    print(f'== Identity (4), n = {len(keys)}: labeled gain {ci(g)}; KL estimate {ci(k)}; gain - KL {ci(g - k)}; '
          f'relative gap {(g.mean() - k.mean()) / g.mean():+.1%}')
    for p in pd.Series(pat).value_counts().pipe(lambda s: s[s >= 100]).index:
        m = pat == p
        print(f'   {p:5s} n = {m.sum():4d}: gain {g[m].mean():+.4f}, KL {k[m].mean():+.4f}, gain - KL {ci((g - k)[m])}')


def p3(a):
    S, F = a.seeds, a.folds
    paths = {'LAMP': f'{a.pool}/lattice_full/lattice_full', 'first-order pool': f'{a.pool}/lattice_full/pool_global',
             'GBDT tuned, cw': f'{a.p3tab}/hgb'}
    paths.update({v: f'{a.rev}/{v}' for v in ('lamp_re', 'lamp_priorfree', 'rfm', 'gbdt_mdrop')})
    paths['latent Gaussian PoE'] = f'{a.gpoe}/gpoe'
    M = {k: load(v, S, F, 'p3') for k, v in paths.items()}
    M = {k: v for k, v in M.items() if v is not None}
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
    print(f'== Masking (n = {len(rids)})')
    print(t.pivot(index='scenario', columns='model', values='auc').loc[SC].round(4).to_string())
    print(t.pivot(index='scenario', columns='model', values='nll').loc[SC].round(4).to_string())
    cmp_ = pd.DataFrame([dict(scenario=sc, comparison=f'LAMP - {B}', metric=met,
                              **{k: v for k, v in paired_diff(lst(M['LAMP'], sc), lst(M[B], sc), met, a.n_boot).items()
                                 if k in ('diff', 'lo', 'hi')})
                         for sc in ['base', 'mcar_I_0.7', 'mcar_B_0.7', 'mnary_B_0.5_b2']
                         for B in a.cmp or ('gbdt_mdrop', 'lamp_priorfree') for met in ('auc', 'nll')])
    print(cmp_.round(4).to_string(index=False))


def phase(a):
    S, F = a.seeds, [0]
    paths = {'LAMP': f'{a.pool}/lattice_full_phase/lattice_full', 'first-order pool': f'{a.pool}/lattice_phase/pool_global',
             'GBDT fixed config': f'{a.pool}/lattice_phase/joint_fixed'}
    paths.update({v: f'{a.rev}/{v}' for v in REV})
    paths['latent Gaussian PoE'] = f'{a.gpoe}/gpoe'
    M = {k: load(v, S, F) for k, v in paths.items()}
    M = {k: v for k, v in M.items() if v is not None}
    G = groups(M['LAMP']); G.pop('no I and no B')
    table(M, G, a.n_boot, cmp_models=a.cmp or ('lamp_re', 'lamp_priorfree', 'lamp_priorw', 'gbdt_mdrop', 'rfm', 'psub', 'first-order pool'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', default='p2/v2/pool'); ap.add_argument('--rev', default='p2/v2/pool/review')
    ap.add_argument('--main', default='p2/v2/runs/meds_none'); ap.add_argument('--p3tab', default='p2/v2/p3/runs')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--cmp', nargs='+', default=None, help='models compared with LAMP')
    ap.add_argument('--gpoe', default='p2/v2/pool/gpoe')
    ap.add_argument('--part', choices=['cv', 'weights', 'identity', 'p3', 'phase'], required=True)
    a = ap.parse_args()
    {'cv': cv, 'weights': weights, 'identity': identity, 'p3': p3, 'phase': phase}[a.part](a)


if __name__ == '__main__':
    main()

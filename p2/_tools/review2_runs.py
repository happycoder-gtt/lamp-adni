#!/usr/bin/env python3
"""review2_runs.py - Second round of review-driven analyses (notes/43; declared before running).

  stack_free   same parameterisation as LAMP, weights in [-5, 5], no ridge (unconstrained stacking)
  stack_lr     multinomial logistic regression on the log-prior and the out-of-fold evidences of the 15 experts
  --p3h        masking of CSF that depends on an OBSERVED modality: probability increases with hippocampal volume
               (ST29SV + ST88SV), rate 0.5, beta 2; predictions of LAMP, first-order pool, LAMP with the mask-free
               prior and the GBDT trained with modality dropout -> fold<f>_p3h.csv

Needs the subset-expert cache of pool_lattice_full.py. Resumable; --budget seconds.
"""
import argparse, itertools, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

K = ['CN', 'MCI', 'AD']
DROP_P, N_COPIES = 0.3, 2
HIPPO = ['I__ST29SV', 'I__ST88SV']
SCEN = dict(id='mnarxI_B_0.5_b2', kind='mnar_x', target=('B',), rate=0.5, beta=2.0)


def fit_theta_free(lp0, ev, act, y, pc):
    n, p, _ = ev.shape
    evr = ev * act[:, :, None]

    def f(th):
        lp = pc.norm_log(lp0 + (evr * th[None, :, None]).sum(1))
        g = np.exp(lp); g[np.arange(n), y] -= 1
        return -lp[np.arange(n), y].mean(), np.einsum('nk,nmk->m', g, evr) / n
    th0 = np.array([1.0] * 4 + [0.0] * (p - 4))
    th = minimize(f, th0, jac=True, method='L-BFGS-B', bounds=[(-5.0, 5.0)] * p).x
    th[act.sum(0) == 0] = 0.0
    return th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180'); ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--out', default='p2/v2/pool/review2'); ap.add_argument('--snp-dir', default='p2/v2/snp_pcs')
    ap.add_argument('--cache', default='p2/v2/pool/lattice_full'); ap.add_argument('--meds', default='none')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0]); ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--budget', type=float, default=1e9); ap.add_argument('--p3h', action='store_true')
    ap.add_argument('--hippo', nargs='+', default=HIPPO, help='imaging columns summed to the hippocampal volume')
    a = ap.parse_args()
    import p3sim
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    from sklearn.linear_model import LogisticRegression
    from p2data import P2Data, FoldPreprocessor, MODS
    import poolcore as pc
    t0 = time.time(); last = 60.0
    data = P2Data(a.wdir, meds_variant=a.meds); co = data.co
    M, nK = len(MODS), len(K)
    subsets = [S for k in range(2, M + 1) for S in itertools.combinations(range(M), k)]
    target = np.array([1.0] * M + [0.0] * len(subsets))
    for s in a.seeds:
        for fd in data.folds(a.splits, s):
            f = fd['fold']
            done = f'{a.out}/_done/seed{s}_fold{f}.json'
            if f not in a.folds or os.path.exists(done):
                continue
            if time.time() - t0 + 1.3 * last > a.budget:
                print(f'hết ngân sách trước s{s} f{f}', flush=True); return
            t1 = time.time()
            data.set_snp(a.snp_dir, s, f, a.splits)
            tr, te = fd['train'], fd['test']
            assert not (set(tr) & set(te))
            fp = FoldPreprocessor(data, require_all=True).fit(tr)

            def arrays(rids):
                X, R = fp.transform(rids)
                return X, np.asarray(R, int), fp.covariates(rids)[0]
            Xtr, Rtr, Ztr = arrays(tr); Xte, Rte, Zte = arrays(te)
            ytr, yte = data.y.loc[tr].values, data.y.loc[te].values
            n = len(ytr)
            pool = pc.fit_pool(Xtr, Rtr, Ztr, ytr, MODS, seed=s, n_classes=nK)
            parts = dict(experts=pool.experts, pi_m=pool.pi_m, prior_pattern=pool.prior_pattern, prior_free=pool.prior_free)
            lpP_oof = pool.oof['log_prior']; ev1_oof = pool.oof['ev']
            ev1_te = pc._evidence(parts, Xte, Rte, Zte, MODS, nK)
            cdir = f'{a.cache}/_cache/seed{s}_fold{f}'
            C = [np.load(f"{cdir}/{''.join(MODS[j] for j in S)}.npz") for S in subsets]
            hi_oof = np.stack([c['ev_oof'] for c in C], 1); hi_te = np.stack([c['ev_te'] for c in C], 1)
            hiA_tr = np.stack([c['act_tr'] for c in C], 1).astype(int); hiA_te = np.stack([c['act_te'] for c in C], 1).astype(int)
            EV_tr = np.concatenate([ev1_oof, hi_oof], 1); A_tr = np.hstack([Rtr, hiA_tr])

            def evr(ev1, R, hiA, hi):
                return np.concatenate([ev1 * R[:, :, None], hi * hiA[:, :, None]], 1)
            E_tr = EV_tr * A_tr[:, :, None]
            th_lamp = pc._fit_theta(lpP_oof, EV_tr, A_tr, ytr, target, 10.0 / n)
            th_free = fit_theta_free(lpP_oof, EV_tr, A_tr, ytr, pc)
            lr = LogisticRegression(C=1.0, max_iter=5000).fit(np.hstack([lpP_oof, E_tr.reshape(n, -1)]), ytr)

            def predict(Xn, Rn, Zn, ev1, hi, hiA, what):
                lpP = pc._log_prior(parts, Rn, Zn, nK, 'pattern')
                E = evr(ev1, Rn, hiA, hi)
                if what == 'stack_lr':
                    return np.log(pc._proba_full(lr, np.hstack([lpP, E.reshape(len(E), -1)]), nK))
                if what == 'fo_fit':
                    return pc.pool_logp(lpP, ev1 * Rn[:, :, None], Rn, pool.weights['global'])
                th = dict(lamp=th_lamp, stack_free=th_free)[what]
                return pc.norm_log(lpP + (E * th[None, :, None]).sum(1))

            for v in ('stack_free', 'stack_lr'):
                L = predict(Xte, Rte, Zte, ev1_te, hi_te, hiA_te, v)
                d = f'{a.out}/{v}/seed{s}'; os.makedirs(d, exist_ok=True)
                df = pd.DataFrame({'RID': te, 'fold': f, 'seed': s, 'pattern': co.loc[te, 'pattern'].values, 'y': yte})
                for j, c in enumerate(K):
                    df[f'p_{c}'] = np.exp(L[:, j])
                df.to_csv(f'{d}/fold{f}_preds.csv', index=False)

            if a.p3h:
                # mask-free prior variant of LAMP (as in review_runs.py)
                lpF_oof = np.zeros((n, nK))
                for itr, ite in pc.inner_splits(ytr, Rtr, s):
                    lpF_oof[ite] = np.log(pc._proba_full(pc._logit_model().fit(Ztr[itr], ytr[itr]), Ztr[ite], nK))
                th_pf = pc._fit_theta(lpF_oof, EV_tr, A_tr, ytr, target, 10.0 / n)
                # GBDT with modality dropout (identical to review_runs.py)
                rng = np.random.default_rng(1000 * s + f)
                va = np.zeros(n, bool)
                for c in range(nK):
                    i = np.where(ytr == c)[0]; va[rng.choice(i, int(round(0.15 * len(i))), replace=False)] = True

                def augment(rows):
                    Xr = {m: Xtr[m][rows] for m in MODS}; Rr, Zr = Rtr[rows], Ztr[rows]
                    Fs, ys = [pc.joint_features(Xr, Rr, Zr, MODS)], [ytr[rows]]
                    for _ in range(N_COPIES):
                        keep = Rr * (rng.random(Rr.shape) >= DROP_P)
                        for i in np.where((keep.sum(1) == 0) & (Rr.sum(1) > 0))[0]:
                            keep[i, rng.choice(np.where(Rr[i] == 1)[0])] = 1
                        Fs.append(pc.joint_features(Xr, keep, Zr, MODS)); ys.append(ytr[rows])
                    return np.vstack(Fs), np.concatenate(ys)
                (Fa, ya), (Fv, yv) = augment(~va), augment(va)
                gd = HGB(random_state=s, **{k: v for k, v in pc.HGB_KW.items() if k != 'validation_fraction'}).fit(Fa, ya, X_val=Fv, y_val=yv)

                pidx = np.array([i for i, r in enumerate(te) if co.at[r, 'pattern'] == 'IGCB'])
                pop = [te[i] for i in pidx]
                order = np.argsort(pop); pidx = pidx[order]; pop = [pop[i] for i in order]
                yp, Zp, Rp = yte[pidx], Zte[pidx], Rte[pidx]
                Xp = {m: Xte[m][pidx] for m in MODS}
                hv = data.raw['I'].loc[pop, a.hippo].astype(float).sum(1, min_count=1).values
                hv = np.where(np.isfinite(hv), hv, np.nanmedian(hv))
                pos = {r: i for i, r in enumerate(pop)}
                rows = {v: [] for v in ('lamp', 'fo_fit', 'lamp_priorfree', 'gbdt_mdrop')}
                frac = []
                for sim in p3sim.SIM_SEEDS:
                    rs, dm = p3sim.drop_mask(pop, yp, hv, SCEN, sim, s, f)      # larger volume -> CSF masked more often
                    Rn = Rp.copy(); Rn[[pos[r] for r in rs[dm]], MODS.index('B')] = 0
                    frac.append(float(dm.mean()))
                    actS = np.stack([hiA_te[pidx, k] * Rn[:, list(S)].all(1) for k, S in enumerate(subsets)], 1)
                    out = {v: predict(Xp, Rn, Zp, ev1_te[pidx], hi_te[pidx], actS, v) for v in ('lamp', 'fo_fit')}
                    E = evr(ev1_te[pidx], Rn, actS, hi_te[pidx])
                    out['lamp_priorfree'] = pc.norm_log(pc._log_prior(parts, Rn, Zp, nK, 'free') + (E * th_pf[None, :, None]).sum(1))
                    out['gbdt_mdrop'] = np.log(pc._proba_full(gd, pc.joint_features(Xp, Rn, Zp, MODS), nK))
                    for v, L in out.items():
                        q = pd.DataFrame({'RID': pop, 'scen': SCEN['id'], 'sim': sim, 'y': yp})
                        for j, c in enumerate(K):
                            q[f'p_{c}'] = np.exp(L[:, j])
                        rows[v].append(q)
                for v in rows:
                    d = f'{a.out}/{v}/seed{s}'; os.makedirs(d, exist_ok=True)
                    pd.concat(rows[v]).to_csv(f'{d}/fold{f}_p3h.csv', index=False, float_format='%.8g')
            os.makedirs(os.path.dirname(done), exist_ok=True)
            json.dump(dict(seed=s, fold=f, theta_lamp=np.round(th_lamp, 4).tolist(), theta_free=np.round(th_free, 4).tolist(),
                           masked_frac=(frac if a.p3h else None)), open(done, 'w'))
            last = max(last, time.time() - t1)
            print(f'review2 s{s} f{f}: xong {time.time() - t1:.0f}s', flush=True)
    print('XONG', flush=True)


if __name__ == '__main__':
    main()

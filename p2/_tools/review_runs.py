#!/usr/bin/env python3
"""review_runs.py - Analyses added in response to pre-submission review (notes/39; declared before running).
Per (seed, fold) it writes <out>/<variant>/seed<s>/fold<f>_preds.csv (and _p3.csv with --p3) for

  lamp_re          LAMP re-fitted (regression check against pool_lattice_full.py)
  lamp_priorfree   LAMP with the mask-free prior pi(y | z) instead of pi(y | z, r)                      (R5)
  lamp_priorw      prior pi(y | z) + learned weight on [log pi(y|z,r) - log pi(y|z)] (exploratory)      (R5)
  lamp_lam<v>      LAMP with ridge strength lambda = v in {0, 1, 100, 1000}                             (R9)
  fo_w1, fo_fit    first-order pool with unit weights (PoE) and with fitted weights                     (R6)
  gbdt_mdrop       joint GBDT (fixed configuration) trained with modality dropout                       (R7)
  rfm              reduced-feature model: GBDT on the observed modalities, all rows that have them      (R8)
  psub             pattern submodel: GBDT on rows with exactly that pattern (fallback rfm if < 30 rows) (R8)

Needs the subset-expert cache of pool_lattice_full.py (--cache). Resumable; --budget seconds.

  python p2/_tools/review_runs.py --seeds 0 --p3 --budget 160
"""
import argparse, itertools, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

K = ['CN', 'MCI', 'AD']
LAMS = [0.0, 1.0, 100.0, 1000.0]
DROP_P, N_COPIES, MIN_ROWS = 0.3, 2, 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180'); ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--out', default='p2/v2/pool/review'); ap.add_argument('--snp-dir', default='p2/v2/snp_pcs')
    ap.add_argument('--cache', default='p2/v2/pool/lattice_full')
    ap.add_argument('--meds', default='none')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0]); ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--budget', type=float, default=1e9)
    ap.add_argument('--p3', action='store_true')
    a = ap.parse_args()
    import p3sim
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    from p2data import P2Data, FoldPreprocessor, MODS
    import poolcore as pc
    t0 = time.time(); last = 60.0
    data = P2Data(a.wdir, meds_variant=a.meds); co = data.co
    M, nK = len(MODS), len(K)
    subsets = [S for k in range(2, M + 1) for S in itertools.combinations(range(M), k)]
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
            splits = pc.inner_splits(ytr, Rtr, s)
            pool = pc.fit_pool(Xtr, Rtr, Ztr, ytr, MODS, seed=s, n_classes=nK)
            parts = dict(experts=pool.experts, pi_m=pool.pi_m, prior_pattern=pool.prior_pattern, prior_free=pool.prior_free)
            lpP_oof = pool.oof['log_prior']; ev1_oof = pool.oof['ev']
            lpF_oof = np.zeros((n, nK))
            for itr, ite in splits:                                   # out-of-fold mask-free prior
                lpF_oof[ite] = np.log(pc._proba_full(pc._logit_model().fit(Ztr[itr], ytr[itr]), Ztr[ite], nK))
            ev1_te = pc._evidence(parts, Xte, Rte, Zte, MODS, nK)
            cdir = f'{a.cache}/_cache/seed{s}_fold{f}'
            C = [np.load(f"{cdir}/{''.join(MODS[j] for j in S)}.npz") for S in subsets]
            hi_oof = np.stack([c['ev_oof'] for c in C], 1); hi_te = np.stack([c['ev_te'] for c in C], 1)
            hiA_tr = np.stack([c['act_tr'] for c in C], 1).astype(int); hiA_te = np.stack([c['act_te'] for c in C], 1).astype(int)
            EV_tr = np.concatenate([ev1_oof, hi_oof], 1); A_tr = np.hstack([Rtr, hiA_tr])
            target = np.array([1.0] * M + [0.0] * len(subsets))

            def lattice(ev1, R, hiA, hi, th, lp0):
                ev = np.concatenate([ev1 * R[:, :, None], hi], 1); act = np.hstack([R, hiA])
                return pc.norm_log(lp0 + (ev * (act * th[:len(target)])[:, :, None]).sum(1))

            TH, res = {}, {}
            # --- LAMP (regression check), lambda sensitivity, mask-free prior
            TH['lamp_re'] = pc._fit_theta(lpP_oof, EV_tr, A_tr, ytr, target, 10.0 / n)
            for lam in LAMS:
                TH[f'lamp_lam{lam:g}'] = pc._fit_theta(lpP_oof, EV_tr, A_tr, ytr, target, lam / n)
            TH['lamp_priorfree'] = pc._fit_theta(lpF_oof, EV_tr, A_tr, ytr, target, 10.0 / n)
            one = np.ones((n, 1), int)
            TH['lamp_priorw'] = pc._fit_theta(lpF_oof, np.concatenate([EV_tr, (lpP_oof - lpF_oof)[:, None]], 1),
                                              np.hstack([A_tr, one]), ytr, np.append(target, 1.0), 10.0 / n)

            def predict_all(Xn, Rn, Zn, ev1, hi, hiA):
                lpP = pc._log_prior(parts, Rn, Zn, nK, 'pattern'); lpF = pc._log_prior(parts, Rn, Zn, nK, 'free')
                out = {}
                for v, th in TH.items():
                    if v == 'lamp_priorfree':
                        out[v] = lattice(ev1, Rn, hiA, hi, th, lpF)
                    elif v == 'lamp_priorw':
                        out[v] = lattice(ev1, Rn, hiA, hi, th, lpF + th[-1] * (lpP - lpF))
                    else:
                        out[v] = lattice(ev1, Rn, hiA, hi, th, lpP)
                e1 = ev1 * Rn[:, :, None]
                out['fo_w1'] = pc.pool_logp(lpP, e1, Rn, pool.weights['w1'])
                out['fo_fit'] = pc.pool_logp(lpP, e1, Rn, pool.weights['global'])
                return out
            res = predict_all(Xte, Rte, Zte, ev1_te, hi_te, hiA_te)

            # --- reduced-feature models / pattern submodels (fitted lazily per modality subset)
            rfm_cache, ps_cache = {}, {}

            def feats(X, Z, S):
                return np.hstack([X[MODS[j]] for j in S] + [Z])

            def rfm_model(S):
                if S not in rfm_cache:
                    rows = Rtr[:, list(S)].all(1)
                    ok = rows.sum() >= MIN_ROWS and len(np.unique(ytr[rows])) == nK
                    rfm_cache[S] = HGB(random_state=s, **pc.HGB_KW).fit(feats(Xtr, Ztr, S)[rows], ytr[rows]) if ok else None
                return rfm_cache[S]

            def ps_model(S):
                if S not in ps_cache:
                    key = np.zeros(M, int); key[list(S)] = 1
                    rows = (Rtr == key).all(1)
                    ok = rows.sum() >= MIN_ROWS and len(np.unique(ytr[rows])) == nK
                    ps_cache[S] = HGB(random_state=s, **pc.HGB_KW).fit(feats(Xtr, Ztr, S)[rows], ytr[rows]) if ok else None
                return ps_cache[S]

            def by_pattern(Xn, Rn, Zn, kind):
                L = pc._log_prior(parts, Rn, Zn, nK, 'pattern')          # fallback: prior (no modality / too few rows)
                for key in {tuple(r) for r in Rn}:
                    S = tuple(j for j in range(M) if key[j])
                    if not S:
                        continue
                    rows = (Rn == np.array(key)).all(1)
                    m = ps_model(S) if kind == 'psub' else None
                    m = m if m is not None else rfm_model(S)
                    if m is not None:
                        L[rows] = np.log(pc._proba_full(m, feats(Xn, Zn, S)[rows], nK))
                return L
            res['rfm'] = by_pattern(Xte, Rte, Zte, 'rfm'); res['psub'] = by_pattern(Xte, Rte, Zte, 'psub')

            # --- joint GBDT with modality dropout (original rows + N_COPIES masked copies)
            # early stopping on a person-level validation split, so copies of one person never sit on both sides
            rng = np.random.default_rng(1000 * s + f)
            va = np.zeros(n, bool)
            for c in range(nK):
                i = np.where(ytr == c)[0]; va[rng.choice(i, int(round(0.15 * len(i))), replace=False)] = True

            def augment(rows):
                Xr = {m: Xtr[m][rows] for m in MODS}; Rr, Zr = Rtr[rows], Ztr[rows]
                Fs, ys = [pc.joint_features(Xr, Rr, Zr, MODS)], [ytr[rows]]
                for _ in range(N_COPIES):
                    keep = Rr * (rng.random(Rr.shape) >= DROP_P)
                    for i in np.where((keep.sum(1) == 0) & (Rr.sum(1) > 0))[0]:    # keep at least one observed modality
                        keep[i, rng.choice(np.where(Rr[i] == 1)[0])] = 1
                    Fs.append(pc.joint_features(Xr, keep, Zr, MODS)); ys.append(ytr[rows])
                return np.vstack(Fs), np.concatenate(ys)
            (Fa, ya), (Fv, yv) = augment(~va), augment(va)
            ys = [ya, yv]
            gd = HGB(random_state=s, **{k: v for k, v in pc.HGB_KW.items() if k != 'validation_fraction'}).fit(
                Fa, ya, X_val=Fv, y_val=yv)
            res['gbdt_mdrop'] = np.log(pc._proba_full(gd, pc.joint_features(Xte, Rte, Zte, MODS), nK))

            for v, L in res.items():
                d = f'{a.out}/{v}/seed{s}'; os.makedirs(d, exist_ok=True)
                df = pd.DataFrame({'RID': te, 'fold': f, 'seed': s, 'pattern': co.loc[te, 'pattern'].values, 'y': yte})
                for j, c in enumerate(K):
                    df[f'p_{c}'] = np.exp(L[:, j])
                df.to_csv(f'{d}/fold{f}_preds.csv', index=False)
            minp = {v: float(np.exp(L).min()) for v, L in res.items()}

            if a.p3:
                pidx = np.array([i for i, r in enumerate(te) if co.at[r, 'pattern'] == 'IGCB'])
                pop = [te[i] for i in pidx]
                order = np.argsort(pop); pidx = pidx[order]; pop = [pop[i] for i in order]
                yp, Zp, Rp = yte[pidx], Zte[pidx], Rte[pidx]
                Xp = {m: Xte[m][pidx] for m in MODS}
                ptau = data.raw['B'].loc[pop, 'B__PTAU'].values.astype(float)
                ptau = np.where(np.isfinite(ptau), ptau, np.nanmedian(ptau))
                pos = {r: i for i, r in enumerate(pop)}
                P3V = ['lamp_re', 'lamp_priorfree', 'rfm', 'gbdt_mdrop']
                rows = {v: [] for v in P3V}
                for scen, sim, tgt, dropped in p3sim.all_masks(pop, yp, ptau, s, f):
                    Rn = Rp.copy()
                    for mname in tgt:
                        Rn[[pos[r] for r in dropped], MODS.index(mname)] = 0
                    actS = np.stack([hiA_te[pidx, k] * Rn[:, list(S)].all(1) for k, S in enumerate(subsets)], 1)
                    out = predict_all(Xp, Rn, Zp, ev1_te[pidx], hi_te[pidx], actS)
                    out['rfm'] = by_pattern(Xp, Rn, Zp, 'rfm')
                    out['gbdt_mdrop'] = np.log(pc._proba_full(gd, pc.joint_features(Xp, Rn, Zp, MODS), nK))
                    for v in P3V:
                        df = pd.DataFrame({'RID': pop, 'scen': scen, 'sim': sim, 'y': yp})
                        for j, c in enumerate(K):
                            df[f'p_{c}'] = np.exp(out[v][:, j])
                        rows[v].append(df)
                for v in P3V:
                    pd.concat(rows[v]).to_csv(f'{a.out}/{v}/seed{s}/fold{f}_p3.csv', index=False, float_format='%.8g')

            ref = f'{a.cache}/_done/seed{s}_fold{f}.json'
            dth = None
            if os.path.exists(ref):
                dth = float(np.abs(np.array(json.load(open(ref))['theta']['lattice_full']) - TH['lamp_re']).max())
            os.makedirs(os.path.dirname(done), exist_ok=True)
            json.dump(dict(seed=s, fold=f, theta={k: np.round(v, 4).tolist() for k, v in TH.items()},
                           theta_fo=np.round(pool.weights['global'][0], 4).tolist(), max_dtheta_vs_stored=dth,
                           min_prob=minp, n_aug=int(sum(len(x) for x in ys))), open(done, 'w'), indent=1)
            last = max(last, time.time() - t1)
            print(f'review s{s} f{f}: xong {time.time() - t1:.0f}s, |dtheta| so với bản lưu = {dth}', flush=True)
    print('XONG', flush=True)


if __name__ == '__main__':
    main()

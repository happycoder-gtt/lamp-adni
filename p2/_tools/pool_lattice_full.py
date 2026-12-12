#!/usr/bin/env python3
"""pool_lattice_full.py - Ablation R3 (notes/31): dàn đầy đủ các tập con modality (4 đơn + 6 cặp + 4 bộ ba + 1 bộ bốn),
một bộ trọng số chung. Bằng chứng của từng chuyên gia tập con được lưu đệm (.npz) nên chạy tiếp được (--budget giây).
Đầu ra <out>/<biến thể>/seed<s>/fold<f>_preds.csv: lattice_full (15 chuyên gia), lattice_full_J (15 + J),
lattice_global_re (4 đơn + J, kiểm hồi quy); <out>/_done/seed<s>_fold<f>.json (trọng số) ghi sau cùng.

  python p2/_tools/pool_lattice_full.py --seeds 0 --budget 150
"""
import argparse, itertools, json, os, sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

K = ['CN', 'MCI', 'AD']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180'); ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--out', default='p2/v2/pool/lattice_full'); ap.add_argument('--snp-dir', default='p2/v2/snp_pcs')
    ap.add_argument('--meds', default='none')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0]); ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--budget', type=float, default=1e9)
    ap.add_argument('--p3', action='store_true', help='ghi thêm P3 (mặt nạ p3sim) cho lattice_full và pool_global')
    a = ap.parse_args()
    import p3sim
    from sklearn.ensemble import HistGradientBoostingClassifier
    from p2data import P2Data, FoldPreprocessor, MODS
    import poolcore as pc
    t0 = time.time(); last = 30.0
    data = P2Data(a.wdir, meds_variant=a.meds); co = data.co
    M = len(MODS)
    subsets = [S for k in range(2, M + 1) for S in itertools.combinations(range(M), k)]
    for s in a.seeds:
        for fd in data.folds(a.splits, s):
            f = fd['fold']
            done = f'{a.out}/_done/seed{s}_fold{f}.json'
            done3 = f'{a.out}/_done_p3/seed{s}_fold{f}.json'
            if f not in a.folds or (os.path.exists(done) and (not a.p3 or os.path.exists(done3))):
                continue
            data.set_snp(a.snp_dir, s, f, a.splits)
            tr, te = fd['train'], fd['test']
            assert not (set(tr) & set(te))
            fp = FoldPreprocessor(data, require_all=True).fit(tr)

            def arrays(rids):
                X, R = fp.transform(rids)
                return X, np.asarray(R, int), fp.covariates(rids)[0]
            Xtr, Rtr, Ztr = arrays(tr); Xte, Rte, Zte = arrays(te)
            ytr, yte = data.y.loc[tr].values, data.y.loc[te].values
            n, nK = len(ytr), len(K)
            splits = pc.inner_splits(ytr, Rtr, s)
            cdir = f'{a.out}/_cache/seed{s}_fold{f}'; os.makedirs(cdir, exist_ok=True)
            # --- chuyên gia tập con bậc >= 2 (lưu đệm từng cái)
            for S in subsets:
                name = ''.join(MODS[j] for j in S); cf = f'{cdir}/{name}.npz'
                if os.path.exists(cf):
                    continue
                if time.time() - t0 + 1.3 * last > a.budget:
                    print(f'hết ngân sách tại s{s} f{f} chuyên gia {name}', flush=True); return
                t1 = time.time()
                a_tr, a_te = Rtr[:, S].all(1), Rte[:, S].all(1)
                Ftr = np.hstack([Xtr[MODS[j]] for j in S] + [Ztr]); Fte = np.hstack([Xte[MODS[j]] for j in S] + [Zte])
                ev_oof, ev_te, ok = np.zeros((n, nK)), np.zeros((len(yte), nK)), True
                if a_tr.sum() < 30 or len(np.unique(ytr[a_tr])) < 2:
                    ok = False
                else:
                    for itr, ite in splits:
                        itr, ite = itr[a_tr[itr]], ite[a_tr[ite]]
                        if len(ite) == 0 or len(itr) < 30 or len(np.unique(ytr[itr])) < 2:
                            continue
                        h = HistGradientBoostingClassifier(random_state=s, **pc.HGB_KW).fit(Ftr[itr], ytr[itr])
                        pi = pc._logit_model().fit(Ztr[itr], ytr[itr])
                        ev_oof[ite] = np.log(pc._proba_full(h, Ftr[ite], nK)) - np.log(pc._proba_full(pi, Ztr[ite], nK))
                    h = HistGradientBoostingClassifier(random_state=s, **pc.HGB_KW).fit(Ftr[a_tr], ytr[a_tr])
                    pi = pc._logit_model().fit(Ztr[a_tr], ytr[a_tr])
                    if a_te.any():
                        ev_te[a_te] = np.log(pc._proba_full(h, Fte[a_te], nK)) - np.log(pc._proba_full(pi, Zte[a_te], nK))
                np.savez(cf, ev_oof=ev_oof, ev_te=ev_te, act_tr=a_tr & ok, act_te=a_te & ok, n_train=int(a_tr.sum()))
                last = max(last, time.time() - t1)
                print(f's{s} f{f} {name}: n_train={int(a_tr.sum())} {time.time() - t1:.0f}s', flush=True)
            if time.time() - t0 + 90 > a.budget:
                print(f'hết ngân sách trước bước cuối s{s} f{f}', flush=True); return
            # --- bước cuối: 4 đơn + J (fit_lattice), ghép bằng chứng, fit trọng số chung, dự đoán
            pool = pc.fit_lattice(Xtr, Rtr, Ztr, ytr, MODS, seed=s, n_classes=nK)
            parts = dict(experts=pool.experts, pi_m=pool.pi_m, prior_pattern=pool.prior_pattern, prior_free=pool.prior_free)
            lp0_oof = pool.oof['log_prior']; lp0_te = pc._log_prior(parts, Rte, Zte, nK, 'pattern')
            ev1_oof = pool.oof['ev']; ev1_te = pc._evidence(parts, Xte, Rte, Zte, MODS, nK)
            # J: OOF lấy lại theo cùng phép chia (fit_lattice không lưu) -> tính lại
            Ftr_J = pc.joint_features(Xtr, Rtr, Ztr, MODS); oofJ = np.zeros((n, nK))
            for itr, ite in splits:
                J = HistGradientBoostingClassifier(random_state=s, **pc.HGB_KW).fit(Ftr_J[itr], ytr[itr])
                oofJ[ite] = np.log(pc._proba_full(J, Ftr_J[ite], nK))
            eJ_oof = oofJ - lp0_oof
            eJ_te = np.log(pc._proba_full(pool.J, pc.joint_features(Xte, Rte, Zte, MODS), nK)) - lp0_te
            C = [np.load(f"{cdir}/{''.join(MODS[j] for j in S)}.npz") for S in subsets]
            hi_oof = np.stack([c['ev_oof'] for c in C], 1); hi_te = np.stack([c['ev_te'] for c in C], 1)
            hiA_tr = np.stack([c['act_tr'] for c in C], 1).astype(int); hiA_te = np.stack([c['act_te'] for c in C], 1).astype(int)
            one_tr, one_te = np.ones((n, 1), int), np.ones((len(yte), 1), int)

            def run(ev_tr, A_tr, ev_te_, A_te, target):
                th = pc._fit_theta(lp0_oof, ev_tr, A_tr, ytr, np.array(target, float), 10.0 / n)
                return th, pc.norm_log(lp0_te + (ev_te_ * (A_te * th)[:, :, None]).sum(1))
            res, TH = {}, {}
            TH['lattice_global_re'], res['lattice_global_re'] = run(
                np.concatenate([ev1_oof, eJ_oof[:, None]], 1), np.hstack([Rtr, one_tr]),
                np.concatenate([ev1_te, eJ_te[:, None]], 1), np.hstack([Rte, one_te]), [1] * M + [0])
            TH['lattice_full'], res['lattice_full'] = run(
                np.concatenate([ev1_oof, hi_oof], 1), np.hstack([Rtr, hiA_tr]),
                np.concatenate([ev1_te, hi_te], 1), np.hstack([Rte, hiA_te]), [1] * M + [0] * len(subsets))
            TH['lattice_full_J'], res['lattice_full_J'] = run(
                np.concatenate([ev1_oof, hi_oof, eJ_oof[:, None]], 1), np.hstack([Rtr, hiA_tr, one_tr]),
                np.concatenate([ev1_te, hi_te, eJ_te[:, None]], 1), np.hstack([Rte, hiA_te, one_te]), [1] * M + [0] * len(subsets) + [0])
            assert np.abs(TH['lattice_global_re'] - pool.theta_global).max() < 1e-6, 'theta_global tính lại không khớp'
            for v, L in res.items():
                d = f'{a.out}/{v}/seed{s}'; os.makedirs(d, exist_ok=True)
                df = pd.DataFrame({'RID': te, 'fold': f, 'seed': s, 'pattern': co.loc[te, 'pattern'].values, 'y': yte})
                for j, c in enumerate(K):
                    df[f'logit_{c}'] = L[:, j]
                for j, c in enumerate(K):
                    df[f'p_{c}'] = np.exp(L[:, j])
                df.to_csv(f'{d}/fold{f}_preds.csv', index=False)
            if a.p3:   # P3: người IGCB của test, mặt nạ p3sim (như pool_hgb.py / pool_lattice.py)
                pidx = np.array([i for i, r in enumerate(te) if co.at[r, 'pattern'] == 'IGCB'])
                pop = [te[i] for i in pidx]
                order = np.argsort(pop); pidx = pidx[order]; pop = [pop[i] for i in order]
                yp, Zp, Rp = yte[pidx], Zte[pidx], Rte[pidx]
                ptau = data.raw['B'].loc[pop, 'B__PTAU'].values.astype(float)
                ptau = np.where(np.isfinite(ptau), ptau, np.nanmedian(ptau))
                pos = {r: i for i, r in enumerate(pop)}
                th = TH['lattice_full']; Wg = pool.weights['global']
                rows = {'lattice_full': [], 'pool_global': []}
                for scen, sim, target, dropped in p3sim.all_masks(pop, yp, ptau, s, f):
                    Rn = Rp.copy()
                    for mname in target:
                        Rn[[pos[r] for r in dropped], MODS.index(mname)] = 0
                    lp0 = pc._log_prior(parts, Rn, Zp, nK, 'pattern')
                    e1 = ev1_te[pidx] * Rn[:, :, None]
                    actS = np.stack([hiA_te[pidx, k] * Rn[:, list(S)].all(1) for k, S in enumerate(subsets)], 1)
                    ev = np.concatenate([e1, hi_te[pidx]], 1); act = np.hstack([Rn, actS])
                    out = {'lattice_full': pc.norm_log(lp0 + (ev * (act * th)[:, :, None]).sum(1)),
                           'pool_global': pc.pool_logp(lp0, e1, Rn, Wg)}
                    for v, L in out.items():
                        df = pd.DataFrame({'RID': pop, 'scen': scen, 'sim': sim, 'y': yp})
                        for j, c in enumerate(K):
                            df[f'p_{c}'] = np.exp(L[:, j])
                        rows[v].append(df)
                for v in rows:
                    d = f'{a.out}/{v}/seed{s}'; os.makedirs(d, exist_ok=True)
                    pd.concat(rows[v]).to_csv(f'{d}/fold{f}_p3.csv', index=False, float_format='%.8g')
                os.makedirs(os.path.dirname(done3), exist_ok=True)
                json.dump(dict(seed=s, fold=f, n_pop=len(pop)), open(done3, 'w'))
            os.makedirs(os.path.dirname(done), exist_ok=True)
            names = MODS + [''.join(MODS[j] for j in S) for S in subsets]
            json.dump(dict(seed=s, fold=f, names=names, n_train_subset={nm: int(c['n_train']) for nm, c in zip(names[M:], C)},
                           theta={k: np.round(v, 4).tolist() for k, v in TH.items()}), open(done, 'w'), indent=1)
            print(f'lattice_full s{s} f{f}: xong ({time.time() - t0:.0f}s)', flush=True)
    print('XONG', flush=True)


if __name__ == '__main__':
    main()

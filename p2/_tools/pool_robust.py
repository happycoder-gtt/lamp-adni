#!/usr/bin/env python3
"""pool_robust.py - Thí nghiệm ĐL3 (notes/26): pool bền theo cơ chế thiếu (minimax trên tập nhiễm bẩn của prior theo pattern).

Mỗi (seed, fold): fit pool trên train (như pool_hgb.py); với mỗi pattern r cần dùng, ước lượng rủi ro theo lớp từ mọi
người train có đủ modality của r (che xuống r, bằng chứng out-of-fold) và giải t*_alpha(r) (poolcore.minimax_tilt).
Nền: pool_global. Biến thể: nat, rob50 (chính), rob100, em50, oracle (cận trên, dùng nhãn test).
Kịch bản (quần thể IGCB của test, che B, tỷ lệ 0,5, 3 seed mô phỏng): base, mcar, mnary_CN, mnary_MCI, mnary_AD (beta = 2).
Đầu ra <out>/<biến thể>/seed<s>/fold<f>_preds.csv (test tự nhiên; không có em50/oracle) và fold<f>_scen.csv
(RID, scen, sim, y, r_new, p_*); <out>/_done/seed<s>_fold<f>.json (t* theo pattern) ghi sau cùng.

  python p2/_tools/pool_robust.py --jobs 2
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
K = ['CN', 'MCI', 'AD']
ALPHAS = {'rob50': 0.5, 'rob100': 1.0}
NAT = ('nat', 'rob50', 'rob100')
SCV = ('nat', 'rob50', 'rob100', 'em50', 'oracle')
RATE, BETA, SIMS = 0.5, 2.0, (0, 1, 2)


def scen_list():
    out = [dict(id='base', kind='base', cls=None), dict(id='mcar', kind='mcar', cls=None)]
    return out + [dict(id=f'mnary_{K[k]}', kind='mnar_y', cls=k) for k in range(3)]


def task(t):
    wdir, splits, out, seed, fold, snp_dir, meds, nthreads = t
    os.environ['OMP_NUM_THREADS'] = str(nthreads)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(nthreads)
    except ImportError:
        pass
    from p2data import P2Data, FoldPreprocessor, MODS
    import poolcore as pc
    import p3sim
    from pool_hgb import oracle_prior
    done = f'{out}/_done/seed{seed}_fold{fold}.json'
    if os.path.exists(done):
        return f'robust s{seed} f{fold}: đã có'
    t0 = time.time()
    data = P2Data(wdir, meds_variant=meds)
    co = data.co
    fd = data.folds(splits, seed)[fold]
    if snp_dir:
        data.set_snp(snp_dir, seed, fold, splits)
    tr, te = fd['train'], fd['test']
    assert not (set(tr) & set(te))
    fp = FoldPreprocessor(data, require_all=True).fit(tr)

    def arrays(rids):
        X, M = fp.transform(rids)
        return X, np.asarray(M, int), fp.covariates(rids)[0]
    Xtr, Rtr, Ztr = arrays(tr)
    ytr = data.y.loc[tr].values
    pool = pc.fit_pool(Xtr, Rtr, Ztr, ytr, MODS, seed=seed, n_classes=len(K))
    W = pool.weights['global']
    parts = dict(experts=pool.experts, pi_m=pool.pi_m, prior_pattern=pool.prior_pattern, prior_free=pool.prior_free)
    tilts = {}

    def tilt_for(key):
        """t*_alpha cho pattern key (tuple 0/1): tham chiếu = người train có mọi modality của key, che xuống key."""
        if key not in tilts:
            r = np.array(key)
            ref = (Rtr >= r).all(1) if r.sum() > 0 else np.ones(len(ytr), bool)
            Rr = np.tile(r, (ref.sum(), 1))
            lp = pc.pool_logp(pc._log_prior(parts, Rr, Ztr[ref], pool.K, 'pattern'), pool.oof['ev'][ref], Rr, W)
            n_nat = int((Rtr == r).all(1).sum())
            pi_src = np.exp(pool.src_prior[key]) if (key in pool.src_prior and n_nat >= 30) else np.exp(pool.log_marg)
            tilts[key] = dict(n_ref=int(ref.sum()), n_nat=n_nat, pi_src=pi_src.round(4).tolist())
            for name, a in ALPHAS.items():
                tt, c, c0 = pc.minimax_tilt(lp, ytr[ref], pi_src, a)
                tilts[key][name] = dict(t=tt.round(4).tolist(), risk=np.round(c, 4).tolist(), risk0=np.round(c0, 4).tolist())
        return tilts[key]

    def variants(X, R, Z, y=None, with_target=False):
        lp = pc.predict_logp(pool, X, R, Z, 'global', 'pattern')
        res = {'nat': lp}
        keys = [tuple(int(v) for v in r) for r in R]
        for name in ALPHAS:
            T = np.array([tilt_for(k)[name]['t'] for k in keys])
            res[name] = pc.norm_log(lp + T)
        if with_target:
            res['em50'] = pc.em_prior_shift(lp, R, pool.src_prior, pool.log_marg, kappa=50.0)[0]
            res['oracle'] = oracle_prior(lp, R, y, pool.src_prior, pool.log_marg)
        return res

    # (i) test tự nhiên
    Xte, Rte, Zte = arrays(te)
    yte = data.y.loc[te].values
    nat = variants(Xte, Rte, Zte)
    for v in NAT:
        d = f'{out}/{v}/seed{seed}'; os.makedirs(d, exist_ok=True)
        df = pd.DataFrame({'RID': te, 'fold': fold, 'seed': seed, 'pattern': co.loc[te, 'pattern'].values, 'y': yte})
        for j, c in enumerate(K):
            df[f'logit_{c}'] = nat[v][:, j]
        for j, c in enumerate(K):
            df[f'p_{c}'] = np.exp(nat[v][:, j])
        df.to_csv(f'{d}/fold{fold}_preds.csv', index=False)

    # (ii) kịch bản: người IGCB của test, che B
    pop = sorted(r for r in te if co.at[r, 'pattern'] == 'IGCB')
    Xp, Rp, Zp = arrays(pop)
    yp = data.y.loc[pop].values
    jB = MODS.index('B')
    rows = {v: [] for v in SCV}; rates = {}
    for sc in scen_list():
        for sim in ((0,) if sc['kind'] == 'base' else SIMS):
            Rn = Rp.copy()
            if sc['kind'] != 'base':
                # p3sim che nhiều hơn ở nhãn 0 => đổi nhãn để lớp đích thành 0
                ysim = yp if sc['cls'] is None else (yp != sc['cls']).astype(int)
                s = dict(id=f"rb_{sc['id']}", kind=sc['kind'], target=('B',), rate=RATE, beta=BETA if sc['kind'] == 'mnar_y' else 0.0)
                _, drop = p3sim.drop_mask(pop, ysim, None, s, sim, seed, fold)
                Rn[drop, jB] = 0
                rates[f"{sc['id']}|{sim}"] = [round(float(drop[yp == k].mean()), 3) for k in range(3)]
            res = variants(Xp, Rn, Zp, yp, with_target=True)
            r_new = [''.join(map(str, r)) for r in Rn]
            for v in SCV:
                df = pd.DataFrame({'RID': pop, 'scen': sc['id'], 'sim': sim, 'y': yp, 'r_new': r_new})
                for j, c in enumerate(K):
                    df[f'p_{c}'] = np.exp(res[v][:, j])
                rows[v].append(df)
    for v in SCV:
        os.makedirs(f'{out}/{v}/seed{seed}', exist_ok=True)
        pd.concat(rows[v]).to_csv(f'{out}/{v}/seed{seed}/fold{fold}_scen.csv', index=False, float_format='%.8g')
    os.makedirs(os.path.dirname(done), exist_ok=True)
    json.dump(dict(seed=seed, fold=fold, n_pop=len(pop), tilts={''.join(map(str, k)): v for k, v in tilts.items()},
                   drop_rate_by_class=rates, seconds=round(time.time() - t0, 1)), open(done, 'w'), indent=1)
    return f'robust s{seed} f{fold}: n_pop={len(pop)} {time.time() - t0:.0f}s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180')
    ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--out', default='p2/v2/pool/robust')
    ap.add_argument('--snp-dir', default='p2/v2/snp_pcs')
    ap.add_argument('--meds', default='none')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--max-tasks', type=int, default=None)
    a = ap.parse_args()
    nthreads = max(1, (os.cpu_count() or 1) // max(1, a.jobs))
    tasks = [(a.wdir, a.splits, a.out, s, f, a.snp_dir, a.meds, nthreads) for s in a.seeds for f in a.folds]
    todo = [t for t in tasks if not os.path.exists(f'{a.out}/_done/seed{t[3]}_fold{t[4]}.json')]
    print(f'{len(tasks) - len(todo)}/{len(tasks)} task đã xong', flush=True)
    todo = todo[:a.max_tasks] if a.max_tasks else todo
    if a.jobs <= 1:
        for t in todo:
            print(task(t), flush=True)
    else:
        import multiprocessing as mp
        with ProcessPoolExecutor(max_workers=a.jobs, mp_context=mp.get_context('spawn')) as ex:
            for msg in ex.map(task, todo):
                print(msg, flush=True)


if __name__ == '__main__':
    main()

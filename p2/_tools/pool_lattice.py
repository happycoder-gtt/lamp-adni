#!/usr/bin/env python3
"""pool_lattice.py - Lattice pool hai mức (notes/28, tiền đăng ký notes/29): 4 chuyên gia modality + 1 chuyên gia bậc
cao J (HGB trên mọi khối, NaN khi vắng), trọng số theo pattern co về trọng số chung (tau = 50). Fit CHỈ trên train.

Đầu ra <out>/<biến thể>/seed<s>/fold<f>_preds.csv: lattice (CHÍNH), lattice_global, joint_fixed, pool_global (kiểm hồi
quy), lattice_bal (lattice chia prior biên - chỉ để so macro-F1); fold<f>_p3.csv cho lattice, lattice_global (mặt nạ
p3sim như pool_hgb.py). <out>/lattice/seed<s>/fold<f>_check.json ghi sau cùng.

  python p2/_tools/pool_lattice.py --max-tasks 1        (mỗi task ~2 phút)
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
K = ['CN', 'MCI', 'AD']
NAT = ('lattice', 'lattice_global', 'joint_fixed', 'pool_global', 'lattice_bal')
P3V = ('lattice', 'lattice_global')


def task(t):
    wdir, splits, out, seed, fold, snp_dir, meds, nthreads = t
    os.environ['OMP_NUM_THREADS'] = str(nthreads)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(nthreads)
    except ImportError:
        pass
    from p2data import P2Data, FoldPreprocessor, MODS
    from sklearn.metrics import roc_auc_score
    import poolcore as pc
    import p3sim
    done = f'{out}/lattice/seed{seed}/fold{fold}_check.json'
    if os.path.exists(done):
        return f'lattice s{seed} f{fold}: đã có'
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
    pool = pc.fit_lattice(Xtr, Rtr, Ztr, ytr, MODS, seed=seed, n_classes=len(K))
    t_fit = time.time() - t0

    Xte, Rte, Zte = arrays(te)
    yte = data.y.loc[te].values
    nat = {v: pc.predict_lattice(pool, Xte, Rte, Zte, v) for v in ('lattice', 'lattice_global', 'joint_fixed')}
    nat['pool_global'] = pc.predict_logp(pool, Xte, Rte, Zte, 'global', 'pattern')
    nat['lattice_bal'] = pc.norm_log(nat['lattice'] - pool.log_marg)
    for v in NAT:
        d = f'{out}/{v}/seed{seed}'; os.makedirs(d, exist_ok=True)
        df = pd.DataFrame({'RID': te, 'fold': fold, 'seed': seed, 'pattern': co.loc[te, 'pattern'].values, 'y': yte})
        for j, c in enumerate(K):
            df[f'logit_{c}'] = nat[v][:, j]
        for j, c in enumerate(K):
            df[f'p_{c}'] = np.exp(nat[v][:, j])
        df.to_csv(f'{d}/fold{fold}_preds.csv', index=False)

    pop = sorted(r for r in te if co.at[r, 'pattern'] == 'IGCB')
    Xp, Rp, Zp = arrays(pop)
    yp = data.y.loc[pop].values
    ptau = data.raw['B'].loc[pop, 'B__PTAU'].values.astype(float)
    ptau = np.where(np.isfinite(ptau), ptau, np.nanmedian(ptau))          # như pool_hgb.py / p3_tab.py
    pos = {r: i for i, r in enumerate(pop)}
    rows = {v: [] for v in P3V}
    for scen, sim, target, dropped in p3sim.all_masks(pop, yp, ptau, seed, fold):
        Rn = Rp.copy()
        for m in target:
            Rn[[pos[r] for r in dropped], MODS.index(m)] = 0
        for v in P3V:
            lp = pc.predict_lattice(pool, Xp, Rn, Zp, v)
            df = pd.DataFrame({'RID': pop, 'scen': scen, 'sim': sim, 'y': yp})
            for j, c in enumerate(K):
                df[f'p_{c}'] = np.exp(lp[:, j])
            rows[v].append(df)
    for v in P3V:
        pd.concat(rows[v]).to_csv(f'{out}/{v}/seed{seed}/fold{fold}_p3.csv', index=False, float_format='%.8g')

    ev = np.array([co.at[r, 'pattern'] != 'none' for r in te])
    json.dump(dict(seed=seed, fold=fold, n_train=len(tr), n_test=len(te), n_pop=len(pop), mods=MODS + ['J'],
                   theta_global=np.round(pool.theta_global, 4).tolist(),
                   theta_pattern={''.join(map(str, k)): np.round(v, 4).tolist() for k, v in pool.theta_pattern.items()},
                   n_pattern={''.join(map(str, k)): v for k, v in pool.n_pattern.items()},
                   auc_test={v: float(roc_auc_score(yte[ev], np.exp(nat[v][ev]), multi_class='ovr', labels=[0, 1, 2])) for v in NAT},
                   tau=pc.LATTICE_TAU, min_n=pc.LATTICE_MIN_N, fit_seconds=round(t_fit, 1), seconds=round(time.time() - t0, 1)),
              open(done, 'w'), indent=1)
    return f'lattice s{seed} f{fold}: fit {t_fit:.0f}s, tổng {time.time() - t0:.0f}s'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180')
    ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--out', default='p2/v2/pool/lattice')
    ap.add_argument('--snp-dir', default='p2/v2/snp_pcs')
    ap.add_argument('--meds', default='none')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--max-tasks', type=int, default=None)
    a = ap.parse_args()
    nthreads = max(1, (os.cpu_count() or 1) // max(1, a.jobs))
    tasks = [(a.wdir, a.splits, a.out, s, f, a.snp_dir, a.meds, nthreads) for s in a.seeds for f in a.folds]
    todo = [t for t in tasks if not os.path.exists(f'{a.out}/lattice/seed{t[3]}/fold{t[4]}_check.json')]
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

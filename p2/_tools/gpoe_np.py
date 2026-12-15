#!/usr/bin/env python3
"""gpoe_np.py - Latent Gaussian product-of-experts baseline (our implementation; notes/41, declared before running).

One MLP encoder per modality block (I, G, C, B) and one for the covariates z gives a diagonal Gaussian in a
32-d latent space. The Gaussians of the available blocks are multiplied with a N(0, I) prior (precision-weighted
mean); an MLP head classifies the fused latent. Loss: cross-entropy + beta * KL(q || N(0, I)).
This follows the fusion mechanism of latent PoE models; it is NOT a re-run of PRA-PoE or CoPoE (those use 3D images).
numpy + autograd (no torch needed). Resumable; --budget seconds.

  python p2/_tools/gpoe_np.py --tune                      # 8 configurations on seed 0 / fold 0 (validation AUC)
  python p2/_tools/gpoe_np.py --seeds 0 1 2 --p3 --budget 160
"""
import argparse, itertools, json, os, sys, time
import numpy as onp
import pandas as pd
import autograd.numpy as np
from autograd import grad
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

K = ['CN', 'MCI', 'AD']
H, D, H2, P_HID = 128, 32, 64, 0.2
GRID = [dict(lr=lr, beta=b, mdrop=md) for lr, b, md in itertools.product([1e-3, 3e-4], [0.0, 1e-3], [0.0, 0.3])]
MAX_EP, PATIENCE, BATCH, WD = 150, 15, 64, 1e-4


def init(dims, rng):
    def lin(i, o):
        return [rng.normal(0, onp.sqrt(2.0 / i), (i, o)), onp.zeros(o)]
    P = {}
    for k, d in dims.items():
        P[k] = lin(d, H) + [rng.normal(0, 0.01, (H, D)), onp.zeros(D), rng.normal(0, 0.01, (H, D)), onp.zeros(D)]
    P['head'] = lin(D, H2) + lin(H2, len(K))
    return P


def forward(P, X, R, keys, eps=None, hmask=None):
    """X: dict of blocks; R: (n, len(keys)) availability (0/1). eps: latent noise (train); hmask: hidden dropout masks."""
    prec_sum = 1.0; mu_sum = 0.0
    for j, k in enumerate(keys):
        W1, b1, Wm, bm, Wv, bv = P[k]
        h = np.maximum(np.dot(X[k], W1) + b1, 0)
        if hmask is not None:
            h = h * hmask[k]
        mu = np.dot(h, Wm) + bm
        lv = np.clip(np.dot(h, Wv) + bv, -5, 5)
        prec = np.exp(-lv) * R[:, j:j + 1]
        prec_sum = prec_sum + prec; mu_sum = mu_sum + prec * mu
    var = 1.0 / prec_sum; mu = mu_sum * var
    z = mu if eps is None else mu + np.sqrt(var) * eps
    W1, b1, W2, b2 = P['head']
    logit = np.dot(np.maximum(np.dot(z, W1) + b1, 0), W2) + b2
    logp = logit - np.log(np.sum(np.exp(logit - np.max(logit, 1, keepdims=True)), 1, keepdims=True)) - np.max(logit, 1, keepdims=True)
    kl = 0.5 * np.mean(np.sum(var + mu ** 2 - 1 - np.log(var), 1))
    return logp, kl


def loss_fn(P, X, R, y, keys, beta, eps, hmask):
    logp, kl = forward(P, X, R, keys, eps, hmask)
    return -np.mean(logp[onp.arange(len(y)), y]) + beta * kl


def train(Xtr, Rtr, ytr, Xva, Rva, yva, keys, cfg, seed):
    rng = onp.random.default_rng(seed)
    P = init({k: Xtr[k].shape[1] for k in keys}, rng)
    flat = [(k, i) for k in P for i in range(len(P[k]))]
    m = {ki: onp.zeros_like(P[ki[0]][ki[1]]) for ki in flat}; v = {ki: onp.zeros_like(P[ki[0]][ki[1]]) for ki in flat}
    g_fn = grad(loss_fn)
    n = len(ytr); best = (onp.inf, None, 0); t = 0; bad = 0
    for ep in range(MAX_EP):
        perm = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            Rb = Rtr[idx].astype(float).copy()
            if cfg['mdrop'] > 0:                                   # modality dropout (z, the last key, is never dropped)
                Rb[:, :-1] *= rng.random((len(idx), len(keys) - 1)) >= cfg['mdrop']
            Xb = {k: Xtr[k][idx] for k in keys}
            eps = rng.normal(size=(len(idx), D))
            hm = {k: (rng.random((len(idx), H)) >= P_HID) / (1 - P_HID) for k in keys}
            G = g_fn(P, Xb, Rb, ytr[idx], keys, cfg['beta'], eps, hm)
            t += 1
            for k, i in flat:
                g = G[k][i]
                m[(k, i)] = 0.9 * m[(k, i)] + 0.1 * g; v[(k, i)] = 0.999 * v[(k, i)] + 0.001 * g * g
                mh = m[(k, i)] / (1 - 0.9 ** t); vh = v[(k, i)] / (1 - 0.999 ** t)
                P[k][i] = P[k][i] - cfg['lr'] * (mh / (onp.sqrt(vh) + 1e-8) + WD * P[k][i])
        lp = predict(P, Xva, Rva, keys)
        nll = -lp[onp.arange(len(yva)), yva].mean()
        if nll < best[0] - 1e-5:
            best = (nll, {k: [a.copy() for a in P[k]] for k in P}, ep + 1); bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return best[1], best[2], float(best[0])


def predict(P, X, R, keys):
    return onp.asarray(forward(P, X, R.astype(float), keys)[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', default='p2/v2/w180'); ap.add_argument('--splits', default='p2/v2/splits')
    ap.add_argument('--out', default='p2/v2/pool/gpoe'); ap.add_argument('--snp-dir', default='p2/v2/snp_pcs')
    ap.add_argument('--tune-dir', default=None, help='directory with tune/best.json (default: --out)')
    ap.add_argument('--meds', default='none')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0]); ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--budget', type=float, default=1e9)
    ap.add_argument('--tune', action='store_true'); ap.add_argument('--p3', action='store_true')
    a = ap.parse_args()
    import p3sim
    from sklearn.metrics import roc_auc_score
    from p2data import P2Data, FoldPreprocessor, MODS
    t0 = time.time(); last = 40.0
    data = P2Data(a.wdir, meds_variant=a.meds); co = data.co
    keys = list(MODS) + ['Z']
    tdir = a.tune_dir or a.out

    def load(s, fd):
        f = fd['fold']
        data.set_snp(a.snp_dir, s, f, a.splits)
        tr, va, te = fd['train'], fd['val'], fd['test']
        assert not (set(tr) & set(te)) and not (set(va) & set(te)) and not (set(tr) & set(va))
        fp = FoldPreprocessor(data, require_all=True).fit(tr)

        def arrays(rids):
            X, R = fp.transform(rids)
            R = onp.asarray(R, int)
            X = {m: onp.nan_to_num(onp.asarray(X[m], float)) * R[:, j:j + 1] for j, m in enumerate(MODS)}
            X['Z'] = onp.nan_to_num(fp.covariates(rids)[0].astype(float))
            return X, onp.hstack([R, onp.ones((len(rids), 1), int)]), data.y.loc[rids].values
        return f, tr, va, te, arrays(tr), arrays(va), arrays(te)

    if a.tune:
        os.makedirs(f'{tdir}/tune', exist_ok=True)
        fd = [x for x in data.folds(a.splits, 0) if x['fold'] == 0][0]
        f, tr, va, te, (Xtr, Rtr, ytr), (Xva, Rva, yva), _ = load(0, fd)
        for i, cfg in enumerate(GRID):
            fn = f'{tdir}/tune/cfg{i}.json'
            if os.path.exists(fn):
                continue
            if time.time() - t0 + 1.3 * last > a.budget:
                print('hết ngân sách', flush=True); return
            t1 = time.time()
            P, ep, nll = train(Xtr, Rtr, ytr, Xva, Rva, yva, keys, cfg, 0)
            auc = roc_auc_score(yva, onp.exp(predict(P, Xva, Rva, keys)), multi_class='ovr', labels=[0, 1, 2])
            json.dump(dict(cfg=cfg, val_auc=float(auc), val_nll=nll, epochs=ep), open(fn, 'w'))
            last = max(last, time.time() - t1)
            print(f'cfg{i} {cfg}: val AUC {auc:.4f}, NLL {nll:.4f}, {ep} epoch, {time.time() - t1:.0f}s', flush=True)
        R_ = [json.load(open(f'{tdir}/tune/cfg{i}.json')) for i in range(len(GRID))]
        best = max(R_, key=lambda r: r['val_auc'])
        json.dump(best, open(f'{tdir}/tune/best.json', 'w'), indent=1)
        print('chọn:', best, flush=True); return

    cfg = json.load(open(f'{tdir}/tune/best.json'))['cfg']
    for s in a.seeds:
        for fd in data.folds(a.splits, s):
            if fd['fold'] not in a.folds or os.path.exists(f"{a.out}/_done/seed{s}_fold{fd['fold']}.json"):
                continue
            if time.time() - t0 + 1.3 * last > a.budget:
                print(f"hết ngân sách trước s{s} f{fd['fold']}", flush=True); return
            t1 = time.time()
            f, tr, va, te, (Xtr, Rtr, ytr), (Xva, Rva, yva), (Xte, Rte, yte) = load(s, fd)
            P, ep, nll = train(Xtr, Rtr, ytr, Xva, Rva, yva, keys, cfg, 1000 * s + f)
            L = predict(P, Xte, Rte, keys)
            d = f'{a.out}/gpoe/seed{s}'; os.makedirs(d, exist_ok=True)
            df = pd.DataFrame({'RID': te, 'fold': f, 'seed': s, 'pattern': co.loc[te, 'pattern'].values, 'y': yte})
            for j, c in enumerate(K):
                df[f'p_{c}'] = onp.exp(L[:, j])
            df.to_csv(f'{d}/fold{f}_preds.csv', index=False)
            if a.p3:
                pidx = onp.array([i for i, r in enumerate(te) if co.at[r, 'pattern'] == 'IGCB'])
                pop = [te[i] for i in pidx]
                order = onp.argsort(pop); pidx = pidx[order]; pop = [pop[i] for i in order]
                yp, Rp = yte[pidx], Rte[pidx]
                Xp = {k: Xte[k][pidx] for k in keys}
                ptau = data.raw['B'].loc[pop, 'B__PTAU'].values.astype(float)
                ptau = onp.where(onp.isfinite(ptau), ptau, onp.nanmedian(ptau))
                pos = {r: i for i, r in enumerate(pop)}
                rows = []
                for scen, sim, tgt, dropped in p3sim.all_masks(pop, yp, ptau, s, f):
                    Rn = Rp.copy()
                    for mname in tgt:
                        Rn[[pos[r] for r in dropped], MODS.index(mname)] = 0
                    Lp = predict(P, Xp, Rn, keys)
                    q = pd.DataFrame({'RID': pop, 'scen': scen, 'sim': sim, 'y': yp})
                    for j, c in enumerate(K):
                        q[f'p_{c}'] = onp.exp(Lp[:, j])
                    rows.append(q)
                pd.concat(rows).to_csv(f'{d}/fold{f}_p3.csv', index=False, float_format='%.8g')
            os.makedirs(f'{a.out}/_done', exist_ok=True)
            json.dump(dict(seed=s, fold=f, cfg=cfg, epochs=ep, val_nll=nll), open(f'{a.out}/_done/seed{s}_fold{f}.json', 'w'))
            last = max(last, time.time() - t1)
            print(f'gpoe s{s} f{f}: {ep} epoch, val NLL {nll:.4f}, {time.time() - t1:.0f}s', flush=True)
    print('XONG', flush=True)


if __name__ == '__main__':
    main()

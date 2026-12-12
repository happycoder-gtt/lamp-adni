"""Checks for poolcore on FAKE data with ADNI-like structure (no ADNI data involved).
Run: python test_poolcore.py
"""
import time
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import poolcore as pc

MODS = ['I', 'G', 'C', 'B']
DIMS = dict(I=60, G=32, C=40, B=4)
# pattern frequencies as in the P2 v2 cohort (order I, G, C, B)
PATS = {(1, 1, 1, 1): 1442, (1, 1, 1, 0): 679, (1, 0, 1, 0): 541, (1, 0, 1, 1): 125,
        (0, 0, 1, 0): 90, (0, 1, 1, 0): 36, (0, 1, 1, 1): 33}


def fake(seed=0):
    rng = np.random.default_rng(seed)
    keys = list(PATS); n = sum(PATS.values())
    R = np.repeat(np.array(keys), [PATS[k] for k in keys], axis=0)
    Z = np.column_stack([rng.normal(73, 7, n), rng.integers(0, 2, n), rng.normal(16, 3, n)])
    late = (R[:, 3] == 0) & (R[:, 0] == 1)                 # "later phase": no B; more CN
    sev = rng.normal(0, 1, n) + 0.03 * (Z[:, 0] - 73) - 0.5 * late     # latent severity
    y = np.digitize(sev, [-0.1, 1.1])                        # 0 CN, 1 MCI, 2 AD
    shared = rng.normal(0, 1, n)                             # noise shared by I and B (violates A1)
    X = {}
    for m in MODS:
        d = DIMS[m]; x = rng.normal(0, 1, (n, d))
        if m == 'I':
            x[:, :8] += 0.7 * sev[:, None] + 0.5 * shared[:, None]; x[:, 8] += 0.6 * np.abs(sev)
        if m == 'B':
            x[:, :2] += 0.9 * sev[:, None] + 0.5 * shared[:, None]
        if m == 'C':
            x[:, :5] += 0.35 * sev[:, None]
        x[R[:, MODS.index(m)] == 0] = np.nan                 # G: pure noise (like 32 SNP PCs)
        X[m] = x
    p = rng.permutation(n)
    return {m: X[m][p] for m in MODS}, R[p], Z[p], y[p]


def ece(logp, y, bins=15):
    p = np.exp(logp); conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        s = (conf > lo) & (conf <= lo + 1 / bins)
        if s.any():
            e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return e


def metrics(logp, y):
    return dict(auc=roc_auc_score(y, np.exp(logp), multi_class='ovr', average='macro'),
                nll=-logp[np.arange(len(y)), y].mean(), ece=ece(logp, y))


def joint_hgb(X, R, Z, y, tr, te, seed):
    F = np.hstack([X[m] for m in MODS] + [Z, R])
    h = HistGradientBoostingClassifier(random_state=seed, **pc.HGB_KW).fit(F[tr], y[tr])
    return np.log(np.clip(h.predict_proba(F[te]), 1e-6, 1))


if __name__ == '__main__':
    X, R, Z, y = fake(0)
    print('n', len(y), 'classes', np.bincount(y))
    rows = []
    for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(Z, y)):
        if f >= 2:
            break
        t0 = time.time()
        sub = lambda idx: {m: X[m][idx] for m in MODS}
        pool = pc.fit_pool(sub(tr), R[tr], Z[tr], y[tr], MODS, seed=0)
        t_fit = time.time() - t0
        Xte = sub(te)

        # --- unit checks -------------------------------------------------
        lp = pc.predict_logp(pool, Xte, R[te], Z[te])
        assert np.allclose(np.exp(lp).sum(1), 1) and np.isfinite(lp).all()
        # (1) a masked modality's values are ignored
        Rm = R[te].copy(); Rm[:, 3] = 0
        junk = dict(Xte); junk['B'] = np.full_like(Xte['B'], 1e6)
        a = pc.predict_logp(pool, Xte, Rm, Z[te]); b = pc.predict_logp(pool, junk, Rm, Z[te])
        assert np.abs(a - b).max() == 0
        # (2) no modality observed -> prediction equals the prior
        R0 = np.zeros_like(R[te])
        p0 = pc.predict_logp(pool, Xte, R0, Z[te])
        parts = dict(experts=pool.experts, pi_m=pool.pi_m, prior_pattern=pool.prior_pattern, prior_free=pool.prior_free)
        assert np.abs(p0 - pc._log_prior(parts, R0, Z[te], pool.K, 'pattern')).max() < 1e-12
        # (3) determinism
        pool2 = pc.fit_pool(sub(tr), R[tr], Z[tr], y[tr], MODS, seed=0)
        assert np.abs(pc.predict_logp(pool2, Xte, R[te], Z[te]) - lp).max() == 0
        # (4) EM correction with no shift leaves the mean prediction close to the source prior
        _, est = pc.em_prior_shift(lp, R[te], pool.src_prior, pool.log_marg)
        dmax = max(np.abs(v - np.exp(pool.src_prior[k])).max() for k, v in est.items())
        print(f'fold {f}: fit {t_fit:.1f}s; checks 1-3 passed; EM prior drift without shift (max abs) {dmax:.3f}')
        print('  weights by |O| (cols I,G,C,B):'); print(np.round(pool.weights['size'][1:], 2))

        res = {'joint_hgb': joint_hgb(X, R, Z, y, tr, te, 0)}
        for v in pc.WEIGHT_VARIANTS:
            res[f'pool_{v}'] = pc.predict_logp(pool, Xte, R[te], Z[te], weights=v)
        res['pool_size_freeprior'] = pc.predict_logp(pool, Xte, R[te], Z[te], prior='free')
        miss = R[te].sum(1) < 4
        for k, v in res.items():
            rows.append(dict(fold=f, model=k, **metrics(v, y[te]),
                             auc_missing=metrics(v[miss], y[te][miss])['auc']))
    import pandas as pd
    pd.set_option('display.width', 200)
    print(pd.DataFrame(rows).groupby('model').mean(numeric_only=True).drop(columns='fold').round(4))

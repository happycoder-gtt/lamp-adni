"""Prior-anchored log-linear pool over per-modality experts (notes/19, notes/20).

    log p(y | x_O, z, r) = log pi(y | z, r) + sum_{m in O} w_m(|O|) * e_m(y) + const
    e_m(y) = log p_m(y | x_m, z) - log pi_m(y | z)          (evidence of modality m)

Everything is fit on the rows passed to fit_pool (train part of one fold). No ADNI I/O here.
Inputs:  X  dict {modality: array (n, d_m)}; rows of a missing modality may hold anything (ignored)
         R  int array (n, M), 1 = modality observed, column order = `mods`
         Z  array (n, d_z), always observed (age / sex / education)
         y  int array (n,), classes 0..K-1
"""
from dataclasses import dataclass, field
import itertools
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EPS = 1e-6
WEIGHT_VARIANTS = ('w1', 'global', 'size')

# Fixed expert configuration (declared before any ADNI run; experts are NOT tuned).
HGB_KW = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=20,
              l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
              n_iter_no_change=20)


def norm_log(l):
    return l - logsumexp(l, axis=1, keepdims=True)


def _logit_model(C=1.0):
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def _proba_full(model, X, K):
    """predict_proba expanded to all K classes (a class may be absent from a small subset)."""
    p = np.full((len(X), K), EPS)
    p[:, model.classes_] = np.clip(model.predict_proba(X), EPS, 1.0)
    return p / p.sum(1, keepdims=True)


@dataclass
class Pool:
    mods: list
    K: int
    seed: int
    experts: dict = field(default_factory=dict)      # m -> HGB on [x_m, z], rows with R_m = 1
    pi_m: dict = field(default_factory=dict)         # m -> logistic on z, rows with R_m = 1
    prior_pattern: object = None                     # logistic on [z, R]   -> pi(y | z, r)
    prior_free: object = None                        # logistic on z        -> pi(y | z)
    weights: dict = field(default_factory=dict)      # variant -> array (M+1, M): row = |O|
    src_prior: dict = field(default_factory=dict)    # pattern tuple -> log class frequencies (train)
    log_marg: np.ndarray = None
    oof: dict = field(default_factory=dict)          # out-of-fold pieces used to fit the weights


def _fit_parts(X, R, Z, y, mods, K, seed):
    """Fit experts, pi_m and priors on the given rows. Returns dict of fitted pieces."""
    parts = dict(experts={}, pi_m={})
    for j, m in enumerate(mods):
        s = R[:, j] == 1
        if s.sum() < 30 or len(np.unique(y[s])) < 2:
            parts['experts'][m] = None
            continue
        parts['experts'][m] = HistGradientBoostingClassifier(random_state=seed, **HGB_KW).fit(
            np.hstack([X[m][s], Z[s]]), y[s])
        parts['pi_m'][m] = _logit_model().fit(Z[s], y[s])
    parts['prior_pattern'] = _logit_model().fit(np.hstack([Z, R]), y)
    parts['prior_free'] = _logit_model().fit(Z, y)
    return parts


def _evidence(parts, X, R, Z, mods, K):
    """e[n, j, k] = log p_m(y|x_m,z) - log pi_m(y|z); zero where modality j is not observed."""
    ev = np.zeros((len(Z), len(mods), K))
    for j, m in enumerate(mods):
        s = R[:, j] == 1
        if parts['experts'][m] is None or s.sum() == 0:
            continue
        lp = np.log(_proba_full(parts['experts'][m], np.hstack([X[m][s], Z[s]]), K))
        lpi = np.log(_proba_full(parts['pi_m'][m], Z[s], K))
        ev[s, j, :] = lp - lpi
    return ev


def _log_prior(parts, R, Z, K, kind):
    if kind == 'pattern':
        return np.log(_proba_full(parts['prior_pattern'], np.hstack([Z, R]), K))
    if kind == 'free':
        return np.log(_proba_full(parts['prior_free'], Z, K))
    raise ValueError(kind)


def pool_logp(log_prior, ev, R, W):
    """W: (M+1, M) weight table indexed by number of observed modalities."""
    w_rows = W[R.sum(1)] * R                                    # (n, M)
    return norm_log(log_prior + (ev * w_rows[:, :, None]).sum(1))


def _fit_w(log_prior, ev, R, y, tau=10.0):
    """Convex fit of w >= 0 on the given rows; ridge tau/n * ||w - 1||^2 shrinks to Prop. 1 (w = 1)."""
    n, M, _ = ev.shape
    active = R.sum(0) > 0
    if n == 0 or not active.any():
        return np.ones(M)
    evr = ev * R[:, :, None]

    def f(w):
        lp = norm_log(log_prior + (evr * w[None, :, None]).sum(1))
        g = np.exp(lp); g[np.arange(n), y] -= 1
        grad = np.einsum('nk,nmk->m', g, evr) / n + 2 * tau / n * (w - 1)
        return -lp[np.arange(n), y].mean() + tau / n * ((w - 1) ** 2).sum(), grad
    res = minimize(f, np.ones(M), jac=True, method='L-BFGS-B', bounds=[(0.0, 5.0)] * M)
    w = res.x
    w[~active] = 1.0
    return w


def inner_splits(y, R, seed, inner_folds=5):
    """Deterministic inner folds (stratified by label x number of observed modalities; rare strata merged)."""
    n = len(y)
    strat = np.array([f'{a}_{b}' for a, b in zip(y, R.sum(1))])
    cnt = {s: (strat == s).sum() for s in np.unique(strat)}
    strat = np.array([s if cnt[s] >= inner_folds else s.split('_')[0] for s in strat])   # rare strata -> label only
    cnt = {s: (strat == s).sum() for s in np.unique(strat)}
    strat = np.array([s if cnt[s] >= inner_folds else 'rare' for s in strat])
    return list(StratifiedKFold(inner_folds, shuffle=True, random_state=seed).split(np.zeros(n), strat))


def fit_pool(X, R, Z, y, mods, seed=0, inner_folds=5, n_classes=None):
    R = np.asarray(R, int); y = np.asarray(y, int); Z = np.asarray(Z, float)
    K = int(n_classes or y.max() + 1); M = len(mods); n = len(y)
    pool = Pool(mods=list(mods), K=K, seed=seed)

    # 1) cross-fitted (out-of-fold) evidence and prior: the weights never see in-sample experts
    oof_ev = np.zeros((n, M, K)); oof_lp = np.zeros((n, K))
    for tr, te in inner_splits(y, R, seed, inner_folds):
        assert len(np.intersect1d(tr, te)) == 0
        parts = _fit_parts({m: X[m][tr] for m in mods}, R[tr], Z[tr], y[tr], mods, K, seed)
        oof_ev[te] = _evidence(parts, {m: X[m][te] for m in mods}, R[te], Z[te], mods, K)
        oof_lp[te] = _log_prior(parts, R[te], Z[te], K, 'pattern')
    pool.oof = dict(ev=oof_ev, log_prior=oof_lp)

    # 2) weights
    size = R.sum(1)
    pool.weights['w1'] = np.ones((M + 1, M))
    w_glob = _fit_w(oof_lp, oof_ev, R, y)
    pool.weights['global'] = np.tile(w_glob, (M + 1, 1))
    W = np.tile(w_glob, (M + 1, 1))
    for k in range(1, M + 1):
        s = size == k
        if s.sum() >= 100:                        # sizes with fewer rows keep the global weights
            W[k] = _fit_w(oof_lp[s], oof_ev[s], R[s], y[s])
    pool.weights['size'] = W

    # 3) refit every piece on all rows
    parts = _fit_parts(X, R, Z, y, mods, K, seed)
    pool.experts, pool.pi_m = parts['experts'], parts['pi_m']
    pool.prior_pattern, pool.prior_free = parts['prior_pattern'], parts['prior_free']

    # 4) class frequencies per pattern (source prior for the label-shift correction)
    c = np.bincount(y, minlength=K) + 1.0
    pool.log_marg = np.log(c / c.sum())
    keys = [tuple(r) for r in R]
    for key in set(keys):
        s = np.array([k == key for k in keys])
        c = np.bincount(y[s], minlength=K) + 1.0
        pool.src_prior[key] = np.log(c / c.sum())
    return pool


def predict_logp(pool, X, R, Z, weights='size', prior='pattern'):
    """Masking a modality = setting its bit in R to 0 (its X is then ignored)."""
    R = np.asarray(R, int); Z = np.asarray(Z, float)
    parts = dict(experts=pool.experts, pi_m=pool.pi_m, prior_pattern=pool.prior_pattern, prior_free=pool.prior_free)
    ev = _evidence(parts, X, R, Z, pool.mods, pool.K)
    return pool_logp(_log_prior(parts, R, Z, pool.K, prior), ev, R, pool.weights[weights])


def em_prior_shift(logp, R, src_prior, log_marg, min_n=50, kappa=0.0, n_iter=500, tol=1e-7):
    """Prop. 0: per-pattern label-shift correction on UNLABELED target rows (Saerens-style EM).
    Works for any model's log-probabilities. Patterns with < min_n rows or no modality are left as is.
    kappa > 0: MAP estimate with a Dirichlet prior of strength kappa centred on the source prior.
    Returns corrected log-probabilities and the estimated target prior per pattern."""
    out = logp.copy(); est = {}
    keys = np.array([tuple(r) for r in np.asarray(R, int)])
    for key in {tuple(k) for k in keys}:
        s = (keys == np.array(key)).all(1)
        if s.sum() < min_n or sum(key) == 0:
            continue
        lsrc = src_prior.get(key, log_marg)
        pi = np.exp(lsrc)
        for _ in range(n_iter):
            post = np.exp(norm_log(logp[s] - lsrc + np.log(pi + 1e-12)))
            new = (post.sum(0) + kappa * np.exp(lsrc)) / (s.sum() + kappa)
            done = np.abs(new - pi).max() < tol
            pi = new
            if done:
                break
        est[key] = pi
        out[s] = norm_log(logp[s] - lsrc + np.log(pi + 1e-12))
    return out, est


def minimax_tilt(logp_ref, y_ref, pi_src, alpha, min_per_class=10):
    """ĐL3(ii): t* = argmin_t (1-alpha) * sum_y pi_src[y] c_y(t) + alpha * max_y c_y(t),
    c_y(t) = mean over reference rows of class y of -log softmax(logp + t)[y]; t[0] = 0.
    Convex in t; solved on a coarse-then-fine grid (K = 3). Returns (t, class risks at t, class risks at 0)."""
    K = logp_ref.shape[1]
    assert K == 3, 'grid solver written for 3 classes'
    cnt = np.bincount(y_ref, minlength=K)

    def risks(T):                                   # T: (G, K) -> (G, K) class-conditional risks
        out = np.zeros((len(T), K))
        for y in range(K):
            s = logp_ref[y_ref == y][None, :, :] + T[:, None, :]          # (G, n_y, K)
            out[:, y] = -(s[:, :, y] - logsumexp(s, axis=2)).mean(1)
        return out
    c0 = risks(np.zeros((1, K)))[0] if cnt.min() > 0 else np.full(K, np.nan)
    if cnt.min() < min_per_class:
        return np.zeros(K), c0, c0

    def solve(center, half, step):
        g = np.arange(-half, half + step / 2, step)
        T = np.array([[0.0, center[1] + a, center[2] + b] for a in g for b in g])
        C = risks(T)
        J = (1 - alpha) * C @ pi_src + alpha * C.max(1)
        i = int(J.argmin())
        return T[i], C[i]
    t, _ = solve(np.zeros(K), 3.0, 0.1)
    t, c = solve(t, 0.1, 0.01)
    return t, c, c0


# ----------------------------------------------------------------------------- lattice pool (notes/28, notes/29)
LATTICE_TAU = 50.0
LATTICE_MIN_N = 30


def joint_features(X, R, Z, mods):
    """Input of the high-order expert J: every block (NaN where the modality is absent), mask bits, z."""
    blocks = []
    for j, m in enumerate(mods):
        b = np.array(X[m], dtype=float, copy=True)
        b[R[:, j] == 0] = np.nan
        blocks.append(b)
    return np.hstack(blocks + [R.astype(float), Z])


def _fit_theta(log_prior, ev, Rext, y, target, lam):
    """Convex fit of theta in [0, 5]^p: mean NLL + lam * ||theta - target||^2. ev: (n, p, K); Rext: (n, p) activity."""
    n, p, _ = ev.shape
    evr = ev * Rext[:, :, None]

    def f(th):
        lp = norm_log(log_prior + (evr * th[None, :, None]).sum(1))
        g = np.exp(lp); g[np.arange(n), y] -= 1
        return (-lp[np.arange(n), y].mean() + lam * ((th - target) ** 2).sum(),
                np.einsum('nk,nmk->m', g, evr) / n + 2 * lam * (th - target))
    th = minimize(f, np.array(target, float), jac=True, method='L-BFGS-B', bounds=[(0.0, 5.0)] * p).x
    th[Rext.sum(0) == 0] = target[Rext.sum(0) == 0]
    return th


def fit_lattice(X, R, Z, y, mods, seed=0, inner_folds=5, n_classes=None):
    """Two-level lattice pool: modality experts + one high-order expert J, pattern weights shrunk to global."""
    R = np.asarray(R, int); y = np.asarray(y, int); Z = np.asarray(Z, float)
    pool = fit_pool(X, R, Z, y, mods, seed=seed, inner_folds=inner_folds, n_classes=n_classes)
    K, M, n = pool.K, len(mods), len(y)
    F = joint_features(X, R, Z, mods)
    oof_lpJ = np.zeros((n, K))
    for tr, te in inner_splits(y, R, seed, inner_folds):
        J = HistGradientBoostingClassifier(random_state=seed, **HGB_KW).fit(F[tr], y[tr])
        oof_lpJ[te] = np.log(_proba_full(J, F[te], K))
    oof_lp = pool.oof['log_prior']
    ev = np.concatenate([pool.oof['ev'], (oof_lpJ - oof_lp)[:, None, :]], axis=1)       # (n, M+1, K)
    Rext = np.hstack([R, np.ones((n, 1), int)])
    target0 = np.array([1.0] * M + [0.0])
    th_g = _fit_theta(oof_lp, ev, Rext, y, target0, 10.0 / n)
    th_pat, n_pat = {}, {}
    keys = np.array([tuple(r) for r in R])
    for key in {tuple(int(v) for v in k) for k in keys}:
        s = (keys == np.array(key)).all(1)
        n_pat[key] = int(s.sum())
        if s.sum() >= LATTICE_MIN_N:
            th_pat[key] = _fit_theta(oof_lp[s], ev[s], Rext[s], y[s], th_g, LATTICE_TAU / s.sum())
    pool.J = HistGradientBoostingClassifier(random_state=seed, **HGB_KW).fit(F, y)
    pool.theta_global, pool.theta_pattern, pool.n_pattern = th_g, th_pat, n_pat
    return pool


def predict_lattice(pool, X, R, Z, variant='lattice'):
    """variant: 'lattice' (pattern weights, shrunk), 'lattice_global', 'joint_fixed' (expert J alone)."""
    R = np.asarray(R, int); Z = np.asarray(Z, float)
    parts = dict(experts=pool.experts, pi_m=pool.pi_m, prior_pattern=pool.prior_pattern, prior_free=pool.prior_free)
    lpJ = np.log(_proba_full(pool.J, joint_features(X, R, Z, pool.mods), pool.K))
    if variant == 'joint_fixed':
        return lpJ
    lp0 = _log_prior(parts, R, Z, pool.K, 'pattern')
    ev = np.concatenate([_evidence(parts, X, R, Z, pool.mods, pool.K), (lpJ - lp0)[:, None, :]], axis=1)
    Rext = np.hstack([R, np.ones((len(R), 1), int)])
    if variant == 'lattice_global':
        TH = np.tile(pool.theta_global, (len(R), 1))
    else:
        TH = np.array([pool.theta_pattern.get(tuple(int(v) for v in r), pool.theta_global) for r in R])
    return norm_log(lp0 + (ev * (TH * Rext)[:, :, None]).sum(1))

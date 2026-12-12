"""Synthetic checks for the prior-anchored log-linear pool (Propositions 0-3).

Generative model (everything analytic):
  y ~ Cat(p_y), K classes;  M modalities, each x_m in R^d
  x | y ~ N(mu_y, Sigma),  Sigma = (1-rho) I + rho (J_M kron I_d)
  => Sigma_mm = I_d, cross-modality covariance rho*I_d (A1 holds iff rho = 0)
  R_m | y ~ Bern(sigmoid(a + beta * s_m * (y - 1)))   (A2: depends on y only)
"""
import itertools, json, sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, expit
from sklearn.linear_model import LogisticRegression

K, M, D = 3, 3, 4
S_DIR = np.array([1.0, -1.0, 0.0])          # direction of label-dependence per modality
EPS = 1e-9


def make_world(seed, sep=0.55, shared=False):
    rng = np.random.default_rng(seed)
    mu = rng.normal(0, sep, size=(K, M, D))  # class means per modality
    if shared:                               # redundant modalities: same signal, correlated noise
        mu = np.repeat(mu[:, :1, :], M, axis=1)
    p_y = np.array([0.40, 0.42, 0.18])       # roughly CN / MCI / AD
    return mu, p_y


def sigma(rho, m=M):
    return (1 - rho) * np.eye(m * D) + rho * np.kron(np.ones((m, m)), np.eye(D))


def sample(n, mu, p_y, rho, beta, a=0.6, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(K, size=n, p=p_y)
    u = rng.normal(size=(n, 1, D))                       # shared factor
    e = rng.normal(size=(n, M, D))
    x = mu[y] + np.sqrt(rho) * u + np.sqrt(1 - rho) * e  # (n, M, D)
    pr = expit(a + beta * S_DIR[None, :] * (y[:, None] - 1))
    r = (rng.random((n, M)) < pr).astype(int)
    return x, y, r


def p_r_given_y(beta, a=0.6):
    """P(R = r | y) for all 2^M patterns -> dict r(tuple) -> (K,)"""
    pr = expit(a + beta * S_DIR[None, :] * (np.arange(K)[:, None] - 1))  # (K, M)
    out = {}
    for r in itertools.product([0, 1], repeat=M):
        rr = np.array(r)
        out[r] = np.prod(np.where(rr[None, :] == 1, pr, 1 - pr), axis=1)
    return out


def gauss_loglik(x, mu, cov):
    """log N(x; mu_k, cov) for each class k. x:(n,p) mu:(K,p) -> (n,K)"""
    L = np.linalg.cholesky(cov)
    diff = x[:, None, :] - mu[None, :, :]
    z = np.linalg.solve(L, diff.reshape(-1, diff.shape[-1]).T).T.reshape(diff.shape)
    return -0.5 * (z ** 2).sum(-1) - np.log(np.diag(L)).sum() - 0.5 * x.shape[1] * np.log(2 * np.pi)


def norm_log(l):
    return l - logsumexp(l, axis=1, keepdims=True)


def oracle_logpost(x, r, mu, rho, log_prior_by_r):
    """Exact log p(y | x_O, R=r) for each row (uses the joint Gaussian on O)."""
    n = len(x)
    out = np.zeros((n, K))
    pats = {}
    for i, key in enumerate(map(tuple, r)):
        pats.setdefault(key, []).append(i)
    for key, idx in pats.items():
        idx = np.array(idx)
        obs = [m for m in range(M) if key[m]]
        lp = np.tile(log_prior_by_r[key], (len(idx), 1))
        if obs:
            xo = x[idx][:, obs, :].reshape(len(idx), -1)
            muo = mu[:, obs, :].reshape(K, -1)
            lp = lp + gauss_loglik(xo, muo, sigma(rho, len(obs)))
        out[idx] = norm_log(lp)
    return out


def oracle_evidence(x, mu):
    """Exact unimodal evidence e_m = log p(x_m | y) (up to const in y). -> (n, M, K)"""
    return np.stack([gauss_loglik(x[:, m, :], mu[:, m, :], np.eye(D)) for m in range(M)], axis=1)


def nll(logp, y):
    return -logp[np.arange(len(y)), y].mean()


def acc(logp, y):
    return (logp.argmax(1) == y).mean()


def freq_log(y, alpha=1.0):
    c = np.bincount(y, minlength=K) + alpha
    return np.log(c / c.sum())


def pattern_log_prior(y, r, alpha=1.0):
    """log pi(y | R=r) by smoothed frequencies; fallback = marginal."""
    marg = freq_log(y, alpha)
    out = {key: marg for key in itertools.product([0, 1], repeat=M)}
    keys = np.array([tuple(v) for v in r])
    for key in out:
        sel = (keys == np.array(key)).all(1)
        if sel.sum() > 0:
            out[key] = freq_log(y[sel], alpha)
    return out


def fit_experts(x, y, r, C=10.0):
    """One multinomial logistic expert per modality, trained on available cases.
    Returns function giving evidence e_m = log p_m(y|x_m) - log pi_m(y)."""
    models, logpis = [], []
    for m in range(M):
        sel = r[:, m] == 1
        clf = LogisticRegression(C=C, max_iter=2000).fit(x[sel, m, :], y[sel])
        models.append(clf)
        logpis.append(freq_log(y[sel]))

    def evidence(xn):
        ev = np.zeros((len(xn), M, K))
        for m in range(M):
            ev[:, m, :] = np.log(models[m].predict_proba(xn[:, m, :]) + EPS) - logpis[m]
        return ev
    return evidence


def pool(ev, r, log_prior_rows, w=None):
    w = np.ones(M) if w is None else w
    return norm_log(log_prior_rows + (ev * (r[:, :, None] * w[None, :, None])).sum(1))


def rows_prior(r, log_prior_by_r):
    return np.stack([log_prior_by_r[tuple(v)] for v in r])


def fit_weights(ev, r, lp_rows, y):
    """Convex fit of w >= 0 (NLL), prior term fixed."""
    def f(w):
        lp = pool(ev, r, lp_rows, w)
        p = np.exp(lp)
        g_logit = p.copy(); g_logit[np.arange(len(y)), y] -= 1      # dNLL/dlogit
        g = np.einsum('nk,nmk->m', g_logit, ev * r[:, :, None]) / len(y)
        return nll(lp, y), g
    res = minimize(f, np.ones(M), jac=True, method='L-BFGS-B', bounds=[(0, None)] * M)
    return res.x


def mask_features(x, r):
    return np.hstack([(x * r[:, :, None]).reshape(len(x), -1), r])


def em_prior(logp_src, log_pi_src, n_iter=200):
    """Saerens-style EM: re-estimate class prior on unlabeled target rows."""
    pi = np.exp(log_pi_src)
    for _ in range(n_iter):
        lp = norm_log(logp_src - log_pi_src + np.log(pi + EPS))
        new = np.exp(lp).mean(0)
        if np.abs(new - pi).max() < 1e-7:
            break
        pi = new
    return np.log(pi + EPS)


def tc_bound(rho, m):
    """Conditional total correlation of m modalities given y (nats)."""
    return -0.5 * D * ((m - 1) * np.log(1 - rho) + np.log(1 + (m - 1) * rho))


# ---------------------------------------------------------------- experiments
def exp1(seeds, n_train_list=(2000, 20000), n_test=100000):
    """Prop 1: rho = 0, label-dependent missingness; excess NLL over the exact posterior."""
    rows = []
    for n_train in n_train_list:
        for beta in (0.0, 1.0, 2.0):
            for s in seeds:
                mu, p_y = make_world(s)
                xtr, ytr, rtr = sample(n_train, mu, p_y, 0.0, beta, seed=1000 + s)
                xte, yte, rte = sample(n_test, mu, p_y, 0.0, beta, seed=2000 + s)
                true_prior = {k: norm_log((np.log(p_y) + np.log(v))[None])[0] for k, v in p_r_given_y(beta).items()}
                orc = oracle_logpost(xte, rte, mu, 0.0, true_prior)
                base = nll(orc, yte)
                # pool with exact experts and exact prior (must equal oracle)
                exact = pool(oracle_evidence(xte, mu), rte, rows_prior(rte, true_prior))
                # pool with learned experts and estimated prior
                ev = fit_experts(xtr, ytr, rtr)
                est_prior = pattern_log_prior(ytr, rtr)
                pl = pool(ev(xte), rte, rows_prior(rte, est_prior))
                # pool that ignores the pattern in the prior (marginal prior)
                marg = np.tile(freq_log(ytr), (n_test, 1))
                pl_marg = pool(ev(xte), rte, marg)
                # joint logistic on zero-filled features + mask
                jl = LogisticRegression(C=10.0, max_iter=3000).fit(mask_features(xtr, rtr), ytr)
                jlp = np.log(jl.predict_proba(mask_features(xte, rte)) + EPS)
                # one model per pattern
                pp = np.zeros((n_test, K)); ktr = np.array([tuple(v) for v in rtr]); kte = np.array([tuple(v) for v in rte])
                for key in itertools.product([0, 1], repeat=M):
                    st, se = (ktr == np.array(key)).all(1), (kte == np.array(key)).all(1)
                    obs = [m for m in range(M) if key[m]]
                    if se.sum() == 0:
                        continue
                    if not obs or st.sum() < 30 or len(np.unique(ytr[st])) < K:
                        pp[se] = est_prior[key]
                    else:
                        c = LogisticRegression(C=10.0, max_iter=3000).fit(xtr[st][:, obs, :].reshape(st.sum(), -1), ytr[st])
                        pp[se] = np.log(c.predict_proba(xte[se][:, obs, :].reshape(se.sum(), -1)) + EPS)
                rows.append(dict(n_train=n_train, beta=beta, seed=s, bayes_nll=base, bayes_acc=acc(orc, yte),
                                 max_abs_diff_exact=float(np.abs(exact - orc).max()),
                                 ex_pool=nll(pl, yte) - base, ex_pool_marg_prior=nll(pl_marg, yte) - base,
                                 ex_joint_mask=nll(jlp, yte) - base, ex_per_pattern=nll(pp, yte) - base))
    return rows


def exp2(seeds, n=200000, n_fit=20000):
    """Prop 2: excess log-loss of w=1 pool vs rho; identity and bound. All modalities observed."""
    rows = []
    for rho in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7):
        for s in seeds:
            mu, p_y = make_world(s)
            x, y, _ = sample(n, mu, p_y, rho, 0.0, seed=3000 + s)
            r = np.ones((n, M), int)
            lp0 = np.tile(np.log(p_y), (n, 1))
            ev = oracle_evidence(x, mu)
            # true posterior and naive-Bayes (w=1) posterior
            lx_y = gauss_loglik(x.reshape(n, -1), mu.reshape(K, -1), sigma(rho))
            true = norm_log(lp0 + lx_y)
            nb = pool(ev, r, lp0)
            excess = nll(nb, y) - nll(true, y)
            log_px = logsumexp(lp0 + lx_y, axis=1)
            log_qx = logsumexp(lp0 + ev.sum(1), axis=1)
            kl_pq = (log_px - log_qx).mean()
            tc_mc = (lx_y[np.arange(n), y] - ev.sum(1)[np.arange(n), y]).mean()
            # tempered pool: w fitted on a separate sample
            xf, yf, _ = sample(n_fit, mu, p_y, rho, 0.0, seed=4000 + s)
            w = fit_weights(oracle_evidence(xf, mu), np.ones((n_fit, M), int), np.tile(np.log(p_y), (n_fit, 1)), yf)
            ex_w = nll(pool(ev, r, lp0, w), y) - nll(true, y)
            rows.append(dict(rho=rho, seed=s, tc_analytic=tc_bound(rho, M), tc_mc=tc_mc, kl_pq=kl_pq,
                             excess_w1=excess, identity_gap=excess - (tc_mc - kl_pq),
                             excess_w_fit=ex_w, w_mean=float(w.mean())))
    return rows


def exp3(seeds, n_train=20000, n_test=100000, n_cal=2000):
    """Prop 0 / corollary: missingness mechanism changes between train and test."""
    rows = []
    for rho in (0.0, 0.3):
        for b_tr, b_te in ((2.0, 2.0), (2.0, 0.0), (2.0, -2.0)):
            for s in seeds:
                mu, p_y = make_world(s)
                xtr, ytr, rtr = sample(n_train, mu, p_y, rho, b_tr, seed=5000 + s)
                xte, yte, rte = sample(n_test, mu, p_y, rho, b_te, seed=6000 + s)
                xca, yca, rca = sample(n_cal, mu, p_y, rho, b_te, seed=7000 + s)   # small labeled target set
                prior_T = {k: norm_log((np.log(p_y) + np.log(v))[None])[0] for k, v in p_r_given_y(b_te).items()}
                base = nll(oracle_logpost(xte, rte, mu, rho, prior_T), yte)
                ev = fit_experts(xtr, ytr, rtr)
                src = pattern_log_prior(ytr, rtr)
                tgt = pattern_log_prior(yca, rca)
                evte = ev(xte)
                w = fit_weights(ev(xtr), rtr, rows_prior(rtr, src), ytr)
                jl = LogisticRegression(C=10.0, max_iter=3000).fit(mask_features(xtr, rtr), ytr)
                jlp = np.log(jl.predict_proba(mask_features(xte, rte)) + EPS)
                src_rows, tgt_rows = rows_prior(rte, src), rows_prior(rte, tgt)
                kte = np.array([tuple(v) for v in rte])

                def em_rows(logp):                      # unlabeled per-pattern prior re-estimation
                    out = logp.copy()
                    for key in itertools.product([0, 1], repeat=M):
                        se = (kte == np.array(key)).all(1)
                        if se.sum() >= 50 and sum(key) > 0:
                            lpi = em_prior(logp[se], src[key])
                            out[se] = norm_log(logp[se] - src[key] + lpi)
                    return out
                p_stale = pool(evte, rte, src_rows, w)
                res = dict(rho=rho, beta_train=b_tr, beta_test=b_te, seed=s, bayes_nll=base,
                           pool_stale=nll(p_stale, yte) - base,
                           pool_labeled_prior=nll(pool(evte, rte, tgt_rows, w), yte) - base,
                           pool_em_prior=nll(em_rows(p_stale), yte) - base,
                           joint_stale=nll(jlp, yte) - base,
                           joint_labeled_prior=nll(norm_log(jlp - src_rows + tgt_rows), yte) - base,
                           joint_em_prior=nll(em_rows(jlp), yte) - base)
                rows.append(res)
    return rows


def exp4(seeds, n=20000):
    """Prop 3: duplicated expert -> fitted weights sum to 1; convexity check."""
    rows = []
    for s in seeds:
        mu, p_y = make_world(s)
        x, y, _ = sample(n, mu, p_y, 0.0, 0.0, seed=8000 + s)
        ev = oracle_evidence(x, mu)
        ev_dup = np.concatenate([ev, ev[:, :1, :]], axis=1)           # modality 0 duplicated as 4th expert
        r = np.ones((n, M + 1), int)
        lp0 = np.tile(np.log(p_y), (n, 1))

        def f(w):
            return nll(norm_log(lp0 + (ev_dup * w[None, :, None]).sum(1)), y)
        res = minimize(f, np.array([1.0, 1.0, 1.0, 1.0]), method='L-BFGS-B', bounds=[(0, None)] * 4)
        w = res.x
        rng = np.random.default_rng(s)                                 # midpoint convexity on random pairs
        viol = 0
        for _ in range(200):
            a, b = rng.uniform(0, 3, 4), rng.uniform(0, 3, 4)
            viol += f((a + b) / 2) > (f(a) + f(b)) / 2 + 1e-12
        rows.append(dict(seed=s, w0_plus_wdup=float(w[0] + w[3]), w1=float(w[1]), w2=float(w[2]), convexity_violations=int(viol)))
    return rows


def exp5(seeds, n=200000, n_fit=20000):
    """Redundant-signal world: analytic optimum w*(O) = 1 / (1 + (|O|-1) rho); weights must depend on O."""
    rows = []
    for rho in (0.0, 0.1, 0.3, 0.5, 0.7):
        for s in seeds:
            mu, p_y = make_world(s, shared=True)
            x, y, r = sample(n, mu, p_y, rho, 0.0, seed=9000 + s)          # MCAR missingness
            xf, yf, rf = sample(n_fit, mu, p_y, rho, 0.0, seed=9500 + s)
            prior = {k: np.log(p_y) for k in itertools.product([0, 1], repeat=M)}
            base = nll(oracle_logpost(x, r, mu, rho, prior), y)
            lp0, lp0f = np.tile(np.log(p_y), (n, 1)), np.tile(np.log(p_y), (n_fit, 1))
            ev, evf = oracle_evidence(x, mu), oracle_evidence(xf, mu)
            w_glob = fit_weights(evf, rf, lp0f, yf)
            size, sizef = r.sum(1), rf.sum(1)
            out = np.zeros((n, K)); out_an = np.zeros((n, K)); w_full = np.nan
            for k in range(M + 1):
                se, sf = size == k, sizef == k
                wk = fit_weights(evf[sf], rf[sf], lp0f[sf], yf[sf]) if k > 0 else np.ones(M)
                if k == M:
                    w_full = float(wk.mean())
                out[se] = pool(ev[se], r[se], lp0[se], wk)
                out_an[se] = pool(ev[se], r[se], lp0[se], np.full(M, 1.0 / (1 + max(k - 1, 0) * rho)))
            rows.append(dict(rho=rho, seed=s, w_star_full=1 / (1 + (M - 1) * rho), w_fit_full=w_full,
                             w_fit_global=float(w_glob.mean()),
                             ex_w1=nll(pool(ev, r, lp0), y) - base,
                             ex_w_global=nll(pool(ev, r, lp0, w_glob), y) - base,
                             ex_w_by_size=nll(out, y) - base, ex_w_analytic=nll(out_an, y) - base))
    return rows


if __name__ == '__main__':
    which = sys.argv[1]
    seeds = list(range(int(sys.argv[2]))) if len(sys.argv) > 2 else list(range(5))
    rows = {'1': exp1, '2': exp2, '3': exp3, '4': exp4, '5': exp5}[which](seeds)
    json.dump(rows, open(f'/home/claude/synth/exp{which}.json', 'w'))
    print('done', which, len(rows))

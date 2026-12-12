#!/usr/bin/env python3
"""paired.py - thống kê ghép cặp theo người dùng chung cho tuần 5 (notes/12).

Quy ước (plan/05 §3.6): paired bootstrap theo người, 2.000 lần, seed bootstrap 0; với mỗi mẫu bootstrap
tính chỉ số cho TỪNG seed mô hình rồi lấy trung bình 3 seed; hiệu = A − B; CI 95% percentile.
AUC macro OvR tính bằng hạng (Mann–Whitney), vector hóa trên mọi mẫu bootstrap -> nhanh trên máy 2 CPU.
Khớp sklearn roc_auc_score(multi_class='ovr', average='macro') (kiểm trong test_paired.py).
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

P = ['p_CN', 'p_MCI', 'p_AD']


def auc_ovr_boot(prob, y, idx):
    """prob (n,3), y (n,), idx (B,m) chỉ số bootstrap -> AUC macro OvR (B,). Xử lý hạng hòa bằng hạng trung bình."""
    B, m = idx.shape
    out = np.zeros(B)
    for k in range(3):
        s = prob[idx, k]                       # (B,m)
        pos = (y[idx] == k)
        r = rankdata(s, axis=1)                # hạng trung bình khi hòa
        n1 = pos.sum(1); n0 = m - n1
        u = (r * pos).sum(1) - n1 * (n1 + 1) / 2
        out += u / (n1 * n0)
    return out / 3


def f1_boot(prob, y, idx):
    pred = prob[idx].argmax(-1); yy = y[idx]
    f = np.zeros(idx.shape[0])
    for k in range(3):
        tp = ((pred == k) & (yy == k)).sum(1); fp = ((pred == k) & (yy != k)).sum(1); fn = ((pred != k) & (yy == k)).sum(1)
        d = 2 * tp + fp + fn
        f += np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
    return f / 3


def ece_boot(prob, y, idx, n_bins=15):
    pb = prob[idx]; conf = pb.max(-1); corr = (pb.argmax(-1) == y[idx]).astype(float)
    b = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)   # bin (lo, hi] như evalp2
    e = np.zeros(idx.shape[0]); m = idx.shape[1]
    for j in range(n_bins):
        w = (b == j)
        nj = w.sum(1)
        e += np.where(nj > 0, np.abs((corr * w).sum(1) - (conf * w).sum(1)) / m, 0.0)
    return e


def brier_boot(prob, y, idx):
    oh = np.eye(3)[y]
    return ((prob[idx] - oh[idx]) ** 2).sum(-1).mean(1)


METRIC = dict(auc=auc_ovr_boot, f1=f1_boot, ece=ece_boot, brier=brier_boot)


def wide(preds, key='RID'):
    """preds dài (key, seed, y, p_*) -> dict seed -> (keys sắp xếp, prob (n,3), y)."""
    out = {}
    for s, ps in preds.groupby('seed'):
        ps = ps.drop_duplicates(key).set_index(key).sort_index()
        out[int(s)] = ps
    return out


def aligned(models, keys, key='RID'):
    """models: dict name -> preds dài. Trả dict name -> list (prob, y) theo seed, cùng thứ tự keys."""
    res = {}
    for name, pr in models.items():
        w = wide(pr, key)
        lst = []
        for s in sorted(w):
            ps = w[s]
            miss = set(keys) - set(ps.index)
            assert not miss, f'{name} seed {s} thiếu {len(miss)} người'
            ps = ps.loc[keys]
            lst.append((ps[P].values.astype(float), ps.y.values.astype(int)))
        ys = [l[1] for l in lst]
        assert all((ys[0] == v).all() for v in ys), f'{name}: nhãn khác nhau giữa seed'
        res[name] = lst
    ys = [v[0][1] for v in res.values()]
    assert all((ys[0] == v).all() for v in ys), 'nhãn khác nhau giữa mô hình'
    return res


def point(lst, metric):
    idx = np.arange(len(lst[0][1]))[None, :]
    return float(np.mean([METRIC[metric](p, y, idx)[0] for p, y in lst]))


def boot_idx(n, n_boot=2000, seed=0, chunk=250):
    rng = np.random.default_rng(seed)
    for k in range(0, n_boot, chunk):
        yield rng.integers(0, n, size=(min(chunk, n_boot - k), n))


def paired_diff(A, B, metric, n_boot=2000, seed=0):
    """A, B: list (prob, y) theo seed, cùng người. Trả dict diff, lo, hi, pA, pB, p_boot (hai phía, xấp xỉ)."""
    n = len(A[0][1])
    vals = []
    for idx in boot_idx(n, n_boot, seed):
        a = np.mean([METRIC[metric](p, y, idx) for p, y in A], 0)
        b = np.mean([METRIC[metric](p, y, idx) for p, y in B], 0)
        vals.append(a - b)
    v = np.concatenate(vals)
    v = v[np.isfinite(v)]
    pa, pb = point(A, metric), point(B, metric)
    p_boot = min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))
    return dict(n=n, A=pa, B=pb, diff=pa - pb, lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)),
                p_boot=float(p_boot))


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def single_ci(lst, metric, n_boot=2000, seed=0):
    n = len(lst[0][1]); vals = []
    for idx in boot_idx(n, n_boot, seed):
        vals.append(np.mean([METRIC[metric](p, y, idx) for p, y in lst], 0))
    v = np.concatenate(vals)
    return point(lst, metric), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

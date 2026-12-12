"""p3sim.py - Kịch bản P3 (notes/12 §8): che modality mô phỏng trên người IGCB ở fold test.

Dùng chung cho p3_tab.py (sklearn/MLP) và bản vá Flex-MoE (patch_main_p3.py) => mặt nạ GIỐNG HỆT giữa các mô hình:
bộ sinh số chỉ phụ thuộc (kịch bản, seed mô phỏng, seed mô hình, fold) và danh sách RID đã sắp xếp.
Không phụ thuộc torch/sklearn (chỉ numpy + scipy).
"""
import zlib
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

SIM_SEEDS = (0, 1, 2)
TARGETS = {'B': ('B',), 'I': ('I',), 'BG': ('B', 'G')}


def scenarios():
    """Danh sách kịch bản theo thứ tự cố định. 'base' = không che."""
    out = [dict(id='base', kind='base', target=(), rate=0.0, beta=0.0)]
    for t in ('B', 'I', 'BG'):
        for r in (0.1, 0.3, 0.5, 0.7):
            out.append(dict(id=f'mcar_{t}_{r:.1f}', kind='mcar', target=TARGETS[t], rate=r, beta=0.0))
    for b in (1.0, 2.0):
        out.append(dict(id=f'mnary_B_0.5_b{b:.0f}', kind='mnar_y', target=('B',), rate=0.5, beta=b))
    for b in (1.0, 2.0):
        out.append(dict(id=f'mnarx_B_0.5_b{b:.0f}', kind='mnar_x', target=('B',), rate=0.5, beta=b))
    return out


def _rng(scen_id, sim_seed, model_seed, fold):
    key = f'{scen_id}|{sim_seed}|{model_seed}|{fold}'.encode()
    return np.random.default_rng(zlib.crc32(key))


def drop_mask(rids, y, ptau_log, scen, sim_seed, model_seed, fold):
    """rids: RID của quần thể P3 (sẽ được sắp xếp); y: nhãn (0 = CN) theo cùng thứ tự rids; ptau_log: log p-tau.
    Trả (rids_sorted, drop bool theo rids_sorted). Kịch bản base -> không ai bị che."""
    order = np.argsort(np.asarray(rids))
    rids_s = np.asarray(rids)[order]
    n = len(rids_s)
    if scen['kind'] == 'base':
        return rids_s, np.zeros(n, bool)
    if scen['kind'] == 'mcar':
        x = np.zeros(n)
    elif scen['kind'] == 'mnar_y':
        x = (np.asarray(y)[order] == 0).astype(float)            # CN bị che nhiều hơn
    elif scen['kind'] == 'mnar_x':
        z = np.asarray(ptau_log, float)[order]
        assert np.isfinite(z).all(), 'thiếu p-tau trong quần thể P3 (IGCB phải có B)'
        x = (z - z.mean()) / (z.std() or 1.0)                     # p-tau cao bị che nhiều hơn
    else:
        raise ValueError(scen['kind'])
    b = scen['beta']
    g0 = brentq(lambda g: expit(g + b * x).mean() - scen['rate'], -30, 30)
    u = _rng(scen['id'], sim_seed, model_seed, fold).random(n)
    return rids_s, u < expit(g0 + b * x)


def all_masks(rids, y, ptau_log, model_seed, fold):
    """Sinh mọi (kịch bản, seed mô phỏng) -> list of (scen_id, sim_seed, target, rids_dropped)."""
    out = []
    for sc in scenarios():
        for k in ((0,) if sc['kind'] == 'base' else SIM_SEEDS):
            rs, d = drop_mask(rids, y, ptau_log, sc, k, model_seed, fold)
            out.append((sc['id'], k, sc['target'], rs[d]))
    return out

#!/usr/bin/env python3
"""pool_lattice_eval.py - Đọc thí nghiệm lattice pool theo tiền đăng ký notes/29 §2. Ghép cặp theo RID, bootstrap 2.000,
seed 0. Chỉ in số tổng hợp.

  python p2/_tools/pool_lattice_eval.py [--part natural|p3]
"""
import argparse, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paired  # noqa: E402
from paired import P, aligned, paired_diff, holm  # noqa: E402


def nll_boot(prob, y, idx):
    lp = np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1))
    return -lp[idx].mean(1)


paired.METRIC['nll'] = nll_boot


def load(d, seeds, folds, kind='preds'):
    parts = []
    for s in seeds:
        for f in folds:
            fn = f'{d}/seed{s}/fold{f}_{kind}.csv'
            if not os.path.exists(fn):
                return None
            parts.append(pd.read_csv(fn).assign(seed=s, fold=f))
    df = pd.concat(parts)
    if 'pattern' in df:
        df = df[df.pattern != 'none']
    common = set.intersection(*[set(g.RID) for _, g in df.groupby('seed')])
    return df[df.RID.isin(common)]


def natural(a):
    M = {v: load(f'{a.lat}/{v}', a.seeds, a.folds) for v in ('lattice', 'lattice_global', 'joint_fixed', 'pool_global', 'lattice_bal')}
    M['hgb'] = load(f'{a.main}/hgb', a.seeds, a.folds); M['demo_lr'] = load(f'{a.main}/demo_lr', a.seeds, a.folds)
    old = load(f'{a.pool}/pool_global', a.seeds, a.folds)
    if old is not None:                                    # kiểm hồi quy: pool_global tính lại = notes/22
        m = M['pool_global'].merge(old, on=['RID', 'seed'], suffixes=('', '_o'))
        print('kiểm hồi quy pool_global: max|Δp| =', float(np.abs(m[P].values - m[[c + '_o' for c in P]].values).max()))
    common = set.intersection(*[set(v.RID) for v in M.values()])
    pat = M['lattice'].drop_duplicates('RID').set_index('RID').pattern
    pat = pat[pat.index.isin(common)]
    G = {'tất cả': pat.index, 'IGCB': pat.index[pat == 'IGCB'], 'thiếu ≥ 1': pat.index[pat != 'IGCB'],
         'không I, B': pat.index[~pat.str.contains('I') & ~pat.str.contains('B')]}
    AL = {g: aligned(M, np.sort(np.asarray(k))) for g, k in G.items()}
    rows = [dict(nhóm=g, n=len(G[g]), mô_hình=m, **{k: paired.point(AL[g][m], k) for k in ('auc', 'f1', 'ece', 'nll')})
            for g in G for m in M]
    tab = pd.DataFrame(rows)
    print('\n== Thiếu tự nhiên: chỉ số (trung bình seed) =='); print(tab.round(4).to_string(index=False))
    pt = tab.pivot(index='mô_hình', columns='nhóm', values='auc')

    def d(A, B, g, met):
        return dict(so_sánh=f'{A} − {B}', nhóm=g, chỉ_số=met, **paired_diff(AL[g][A], AL[g][B], met, a.n_boot))
    main = pd.DataFrame([d('lattice', 'pool_global', 'tất cả', 'auc')])
    cond = pd.DataFrame([d('lattice', 'pool_global', 'không I, B', 'auc')])
    sec = pd.DataFrame([d('lattice', 'hgb', 'tất cả', 'auc'), d('lattice', 'hgb', 'thiếu ≥ 1', 'auc'),
                        d('lattice', 'lattice_global', 'tất cả', 'auc'), d('lattice', 'pool_global', 'thiếu ≥ 1', 'auc')])
    sec['p_holm'] = holm(sec.p_boot.values)
    other = pd.DataFrame([d(A, B, g, met) for A, B, g, met in [
        ('lattice', 'pool_global', 'tất cả', 'nll'), ('lattice', 'hgb', 'tất cả', 'nll'), ('lattice', 'pool_global', 'tất cả', 'ece'),
        ('lattice', 'hgb', 'tất cả', 'ece'), ('lattice_bal', 'hgb', 'tất cả', 'f1'), ('lattice_bal', 'hgb', 'thiếu ≥ 1', 'f1'),
        ('lattice', 'hgb', 'IGCB', 'auc'), ('lattice', 'hgb', 'không I, B', 'auc'), ('lattice', 'demo_lr', 'không I, B', 'auc'),
        ('lattice_global', 'pool_global', 'tất cả', 'auc'), ('lattice_global', 'pool_global', 'không I, B', 'auc'),
        ('lattice', 'joint_fixed', 'tất cả', 'auc'), ('joint_fixed', 'hgb', 'tất cả', 'auc')]])
    cols = ['so_sánh', 'nhóm', 'chỉ_số', 'n', 'A', 'B', 'diff', 'lo', 'hi', 'p_boot']
    print('\n== CHÍNH =='); print(main[cols].round(4).to_string(index=False))
    print('  ⇒ dự đoán chính (CI > 0):', 'ĐƯỢC ỦNG HỘ' if main.lo[0] > 0 else 'KHÔNG được ủng hộ')
    print('\n== ĐIỀU KIỆN KÈM (cận dưới ≥ −0,05) =='); print(cond[cols].round(4).to_string(index=False))
    print('  ⇒', 'đạt' if cond.lo[0] >= -0.05 else 'VI PHẠM')
    print('\n== PHỤ (Holm 4) =='); print(sec[cols + ['p_holm']].round(4).to_string(index=False))
    print('\n== Báo kèm =='); print(other[cols].round(4).to_string(index=False))
    tab.to_csv(f'{a.out}/lattice_metrics.csv', index=False)
    pd.concat([main.assign(họ='chính'), cond.assign(họ='điều kiện'), sec.assign(họ='phụ'), other.assign(họ='kèm')]).to_csv(
        f'{a.out}/lattice_paired.csv', index=False)


def p3(a):
    M = {'lattice': load(f'{a.lat}/lattice', a.seeds, a.folds, 'p3'), 'lattice_global': load(f'{a.lat}/lattice_global', a.seeds, a.folds, 'p3'),
         'hgb': load(f'{a.p3tab}/hgb', a.seeds, a.folds, 'p3'), 'pool_size': load(f'{a.pool}/pool_size', a.seeds, a.folds, 'p3')}
    M = {k: v for k, v in M.items() if v is not None}
    rids = np.sort(np.array(sorted(set.intersection(*[set(v.RID) for v in M.values()]))))

    def lst(df, sc):
        out = []
        for _, h in df[df.scen == sc].groupby(['seed', 'sim']):
            h = h.set_index('RID').loc[rids]; out.append((h[P].values.astype(float), h.y.values.astype(int)))
        return out
    SC = ['base', 'mcar_I_0.7', 'mcar_B_0.7', 'mnary_B_0.5_b2']
    rows = [dict(kịch_bản=sc, mô_hình=m, auc=paired.point(lst(df, sc), 'auc'), nll=paired.point(lst(df, sc), 'nll')) for sc in SC for m, df in M.items()]
    t = pd.DataFrame(rows)
    print(f'\n== P3 (n = {len(rids)}) =='); print(t.pivot(index='kịch_bản', columns='mô_hình', values='auc').loc[SC].round(4).to_string())
    print(t.pivot(index='kịch_bản', columns='mô_hình', values='nll').loc[SC].round(4).to_string())
    cmp_ = pd.DataFrame([dict(so_sánh=f'lattice − {B}', kịch_bản=sc, chỉ_số=met, **paired_diff(lst(M['lattice'], sc), lst(M[B], sc), met, a.n_boot))
                         for sc in SC for B in ('hgb', 'pool_size') if B in M for met in ('auc', 'nll')])
    print(cmp_.drop(columns=['n', 'A', 'B']).round(4).to_string(index=False))
    t.to_csv(f'{a.out}/lattice_p3_metrics.csv', index=False); cmp_.to_csv(f'{a.out}/lattice_p3_paired.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lat', default='p2/v2/pool/lattice')
    ap.add_argument('--pool', default='p2/v2/pool/runs')
    ap.add_argument('--main', default='p2/v2/runs/meds_none')
    ap.add_argument('--p3tab', default='p2/v2/p3/runs')
    ap.add_argument('--out', default='p2/v2/pool')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--part', choices=['all', 'natural', 'p3'], default='all')
    a = ap.parse_args()
    if a.part in ('all', 'natural'):
        natural(a)
    if a.part in ('all', 'p3'):
        p3(a)


if __name__ == '__main__':
    main()

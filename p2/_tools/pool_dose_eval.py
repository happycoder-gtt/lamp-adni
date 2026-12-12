#!/usr/bin/env python3
"""pool_dose_eval.py - Đọc kết quả notes/24 §5: (5.1) đồng nhất thức không nhãn (Hệ quả 2b) có CI;
(5.2) giảm số ca train của pattern đích: Δ(k) = chỉ số(pool) − chỉ số(HGB) trên người pattern đích ở test,
so sánh chính Δ(k nhỏ nhất) − Δ(đủ); (5.3) đối chứng late fusion. Ghép cặp theo RID, bootstrap 2.000, seed 0.
Chỉ in số tổng hợp.

  python p2/_tools/pool_dose_eval.py
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paired  # noqa: E402
from paired import P, aligned, paired_diff, boot_idx  # noqa: E402


def nll_boot(prob, y, idx):
    lp = np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1))
    return -lp[idx].mean(1)


paired.METRIC['nll'] = nll_boot


def load(d, seeds, folds):
    parts = []
    for s in seeds:
        for f in folds:
            fn = f'{d}/seed{s}/fold{f}_preds.csv'
            if not os.path.exists(fn):
                return None
            parts.append(pd.read_csv(fn))
    df = pd.concat(parts)
    df = df[df.pattern != 'none']
    common = set.intersection(*[set(g.RID) for _, g in df.groupby('seed')])   # đủ 5 fold thì = toàn bộ cohort
    return df[df.RID.isin(common)]


def identity(a):
    """5.1: D = [NLL(w1) − NLL(global)] − mean KL(q_global ‖ q_w1), bootstrap theo RID, trung bình seed."""
    g, w = load(f'{a.pool}/pool_global', a.seeds, a.folds), load(f'{a.pool}/pool_w1', a.seeds, a.folds)
    rows = []
    for name, sel in [('tất cả', None)] + [(p, p) for p in ('IGCB', 'IGC', 'IC', 'ICB')]:
        per_seed = []
        for s in a.seeds:
            gs = g[g.seed == s].set_index('RID').sort_index(); ws = w[w.seed == s].set_index('RID').sort_index()
            if sel:
                gs, ws = gs[gs.pattern == sel], ws[ws.pattern == sel]
            assert (gs.index == ws.index).all()
            qg, q1 = np.clip(gs[P].values, 1e-12, 1), np.clip(ws[P].values, 1e-12, 1)
            y = gs.y.values; i = np.arange(len(y))
            per_seed.append((np.log(qg[i, y]) - np.log(q1[i, y]), (qg * (np.log(qg) - np.log(q1))).sum(1)))
        gain = np.mean([p_[0] for p_ in per_seed], 0); kl = np.mean([p_[1] for p_ in per_seed], 0)   # trung bình seed / người
        n = len(gain); bg, bk = [], []
        for idx in boot_idx(n, a.n_boot, 0):
            bg.append(gain[idx].mean(1)); bk.append(kl[idx].mean(1))
        bg, bk = np.concatenate(bg), np.concatenate(bk); d = bg - bk
        rows.append(dict(nhóm=name, n=n, nll_gain=gain.mean(), kl_khong_nhan=kl.mean(), D=gain.mean() - kl.mean(),
                         D_lo=np.percentile(d, 2.5), D_hi=np.percentile(d, 97.5), D_tren_gain=(gain.mean() - kl.mean()) / gain.mean()))
    t = pd.DataFrame(rows)
    print('\n== 5.1 Hệ quả 2b: NLL(w=1) − NLL(w học) so với KL không nhãn =='); print(t.round(4).to_string(index=False))
    return t


def dose(a):
    levels = [l for l in a.levels if os.path.isdir(f'{a.dose}/k{l}')]
    M = {l: {m: load(f'{a.dose}/k{l}/{m}', a.seeds, a.folds) for m in ('hgb', 'pool_size', 'pool_global', 'latefusion')}
         for l in levels}
    levels = [l for l in levels if all(v is not None for v in M[l].values())]
    print('\nmức có đủ kết quả:', levels)
    ref = M[levels[0]]['hgb']
    pat = ref.drop_duplicates('RID').set_index('RID').pattern
    groups = {a.pattern: np.sort(pat.index[pat == a.pattern].values), f'không {a.pattern}': np.sort(pat.index[pat != a.pattern].values)}
    ntr = {}
    for l in levels:
        js = [json.load(open(f'{a.dose}/k{l}/_done/seed{s}_fold{f}.json')) for s in a.seeds for f in a.folds]
        ntr[l] = np.mean([j['n_target_train'] for j in js])
    rows = []
    AL = {}
    for g, keys in groups.items():
        for l in levels:
            al = aligned(M[l], keys); AL[(g, l)] = al
            for met in ('auc', 'nll'):
                for pm in ('pool_size', 'pool_global', 'latefusion'):
                    r = paired_diff(al[pm], al['hgb'], met, a.n_boot)
                    rows.append(dict(nhóm=g, mức=l, n_train_đích=round(ntr[l], 1), chỉ_số=met, so_sánh=f'{pm} − hgb',
                                     A=r['A'], B=r['B'], diff=r['diff'], lo=r['lo'], hi=r['hi']))
    t = pd.DataFrame(rows)
    print(f'\n== 5.2 Δ(k) trên người {a.pattern} ở test (và đối chứng) ==')
    print(t[t.so_sánh == 'pool_size − hgb'].round(4).to_string(index=False))
    print('\n-- pool_global − hgb / latefusion − hgb (pattern đích)')
    print(t[(t.nhóm == a.pattern) & (t.so_sánh != 'pool_size − hgb')].round(4).to_string(index=False))

    def did(g, lo_l, hi_l, pm, met):
        """[pm − hgb](mức thấp) − [pm − hgb](mức đủ), bootstrap cùng chỉ số người."""
        n = len(groups[g]); vals = []
        f = paired.METRIC[met]
        for idx in boot_idx(n, a.n_boot, 0):
            v = 0
            for l, sgn in ((lo_l, 1), (hi_l, -1)):
                al = AL[(g, l)]
                v = v + sgn * (np.mean([f(p_, y, idx) for p_, y in al[pm]], 0) - np.mean([f(p_, y, idx) for p_, y in al['hgb']], 0))
            vals.append(v)
        v = np.concatenate(vals)
        pt = (paired.point(AL[(g, lo_l)][pm], met) - paired.point(AL[(g, lo_l)]['hgb'], met)) - \
             (paired.point(AL[(g, hi_l)][pm], met) - paired.point(AL[(g, hi_l)]['hgb'], met))
        return dict(nhóm=g, so_sánh=f'Δ({lo_l}) − Δ({hi_l}) [{pm}]', chỉ_số=met, diff=pt, lo=np.nanpercentile(v, 2.5), hi=np.nanpercentile(v, 97.5))
    lo_l, hi_l = levels[-1], levels[0]
    d = pd.DataFrame([did(g, lo_l, hi_l, pm, met) for g in groups for pm in ('pool_size', 'pool_global')
                      for met in ('auc', 'nll')])
    print(f'\n== 5.2 So sánh chính: Δ({lo_l}) − Δ({hi_l}) =='); print(d.round(4).to_string(index=False))
    main = d[(d.nhóm == a.pattern) & (d.chỉ_số == 'auc') & d.so_sánh.str.contains('pool_size')].iloc[0]
    print('  ⇒ dự đoán chính (CI > 0):', 'ĐƯỢC ỦNG HỘ' if main.lo > 0 else 'KHÔNG được ủng hộ')
    return t, d, M[hi_l]


def latefusion(a, Mfull):
    main_pool = load(f'{a.pool}/pool_size', a.seeds, a.folds)
    models = dict(Mfull)
    pat = main_pool.drop_duplicates('RID').set_index('RID').pattern
    groups = {'tất cả': pat.index, 'thiếu ≥ 1': pat.index[pat != 'IGCB'],
              'không I, B': pat.index[~pat.str.contains('I') & ~pat.str.contains('B')]}
    rows = []
    for g, keys in groups.items():
        keys = np.sort(np.asarray(keys)); al = aligned(models, keys)
        for A, B in (('pool_size', 'latefusion'), ('latefusion', 'hgb'), ('pool_size', 'hgb')):
            for met in ('auc', 'nll', 'ece'):
                r = paired_diff(al[A], al[B], met, a.n_boot)
                rows.append(dict(nhóm=g, n=len(keys), so_sánh=f'{A} − {B}', chỉ_số=met, A=r['A'], B=r['B'], diff=r['diff'], lo=r['lo'], hi=r['hi']))
    t = pd.DataFrame(rows)
    print('\n== 5.3 Đối chứng late fusion (mức đủ) =='); print(t.round(4).to_string(index=False))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', default='p2/v2/pool/runs')
    ap.add_argument('--dose', default='p2/v2/pool/dose')
    ap.add_argument('--out', default='p2/v2/pool')
    ap.add_argument('--pattern', default='IGC')
    ap.add_argument('--levels', nargs='+', default=['full', '200', '100', '50', '25'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--part', choices=['all', 'identity', 'dose'], default='all')
    a = ap.parse_args()
    if a.part in ('all', 'identity'):
        identity(a).to_csv(f'{a.out}/identity_2b.csv', index=False)
    if a.part in ('all', 'dose'):
        t, d, Mfull = dose(a)
        t.to_csv(f'{a.out}/dose_levels.csv', index=False); d.to_csv(f'{a.out}/dose_main.csv', index=False)
        latefusion(a, Mfull).to_csv(f'{a.out}/latefusion.csv', index=False)


if __name__ == '__main__':
    main()

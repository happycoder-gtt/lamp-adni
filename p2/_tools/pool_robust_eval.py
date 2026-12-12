#!/usr/bin/env python3
"""pool_robust_eval.py - Đọc thí nghiệm ĐL3 (notes/26 §3). W(v) = max_s NLL_s(v) trên họ kịch bản; so sánh chính
W(rob50) − W(nat) (bootstrap ghép cặp theo RID, 2.000 lần; max lấy trong từng mẫu bootstrap). Chỉ in số tổng hợp.

  python p2/_tools/pool_robust_eval.py
"""
import argparse, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paired  # noqa: E402
from paired import P, aligned, paired_diff, boot_idx  # noqa: E402

SC = ['base', 'mcar', 'mnary_CN', 'mnary_MCI', 'mnary_AD']
V = ['nat', 'rob50', 'rob100', 'em50', 'oracle']


def nll_boot(prob, y, idx):
    lp = np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1))
    return -lp[idx].mean(1)


paired.METRIC['nll'] = nll_boot


def load(d, seeds, folds, kind):
    parts = []
    for s in seeds:
        for f in folds:
            fn = f'{d}/seed{s}/fold{f}_{kind}.csv'
            if not os.path.exists(fn):
                return None
            parts.append(pd.read_csv(fn, dtype={'r_new': str}).assign(seed=s, fold=f))
    df = pd.concat(parts)
    common = set.intersection(*[set(g.RID) for _, g in df.groupby('seed')])
    return df[df.RID.isin(common)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rob', default='p2/v2/pool/robust')
    ap.add_argument('--out', default='p2/v2/pool')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--n-boot', type=int, default=2000)
    a = ap.parse_args()
    # --- kịch bản
    S = {v: load(f'{a.rob}/{v}', a.seeds, a.folds, 'scen') for v in V}
    rids = np.sort(S['nat'].RID.unique()); n = len(rids)
    L = {}
    for v in V:
        for sc in SC:
            lst = []
            for _, h in S[v][S[v].scen == sc].groupby(['seed', 'sim']):
                h = h.set_index('RID').loc[rids]
                lst.append((h[P].values.astype(float), h.y.values.astype(int)))
            L[(v, sc)] = lst
    tab = pd.DataFrame([dict(kịch_bản=sc, biến_thể=v, nll=paired.point(L[(v, sc)], 'nll'), auc=paired.point(L[(v, sc)], 'auc'),
                             ece=paired.point(L[(v, sc)], 'ece')) for sc in SC for v in V])
    print(f'\n== ĐL3: NLL theo kịch bản (n = {n} người IGCB, che B 50%) ==')
    pv = tab.pivot(index='kịch_bản', columns='biến_thể', values='nll').loc[SC, V]
    pv.loc['W = max'] = pv.max(0); print(pv.round(4).to_string())
    print('-- AUC'); print(tab.pivot(index='kịch_bản', columns='biến_thể', values='auc').loc[SC, V].round(4).to_string())
    print('-- ECE'); print(tab.pivot(index='kịch_bản', columns='biến_thể', values='ece').loc[SC, V].round(4).to_string())
    # bootstrap: NLL từng (biến thể, kịch bản) trên cùng mẫu người
    B = {k: [] for k in L}
    for idx in boot_idx(n, a.n_boot, 0):
        for k, lst in L.items():
            B[k].append(np.mean([nll_boot(p, y, idx) for p, y in lst], 0))
    B = {k: np.concatenate(v) for k, v in B.items()}
    Wb = {v: np.max([B[(v, sc)] for sc in SC], 0) for v in V}
    Wp = {v: max(paired.point(L[(v, sc)], 'nll') for sc in SC) for v in V}
    rows = []
    for v in ('rob50', 'rob100', 'em50', 'oracle'):
        d = Wb[v] - Wb['nat']
        rows.append(dict(so_sánh=f'W({v}) − W(nat)', diff=Wp[v] - Wp['nat'], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    for sc in SC:
        for v in ('rob50', 'em50'):
            d = B[(v, sc)] - B[('nat', sc)]
            rows.append(dict(so_sánh=f'NLL {v} − nat @ {sc}', diff=paired.point(L[(v, sc)], 'nll') - paired.point(L[('nat', sc)], 'nll'),
                             lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
    cmp_ = pd.DataFrame(rows)
    print('\n== So sánh (âm = tốt hơn) =='); print(cmp_.round(4).to_string(index=False))
    m = cmp_.iloc[0]
    print('  ⇒ dự đoán chính W(rob50) < W(nat), CI < 0:', 'ĐƯỢC ỦNG HỘ' if m.hi < 0 else 'KHÔNG được ủng hộ')
    tab.to_csv(f'{a.out}/robust_scen_metrics.csv', index=False); cmp_.to_csv(f'{a.out}/robust_paired.csv', index=False)
    # --- thiếu tự nhiên: giá của sự bền
    N = {v: load(f'{a.rob}/{v}', a.seeds, a.folds, 'preds') for v in ('nat', 'rob50', 'rob100')}
    N = {k: v[v.pattern != 'none'] for k, v in N.items()}
    pat = N['nat'].drop_duplicates('RID').set_index('RID').pattern
    rows = []
    for g, keys in {'tất cả': pat.index, 'thiếu ≥ 1': pat.index[pat != 'IGCB']}.items():
        keys = np.sort(np.asarray(keys)); al = aligned(N, keys)
        for v in ('rob50', 'rob100'):
            for met in ('nll', 'auc', 'f1', 'ece'):
                r = paired_diff(al[v], al['nat'], met, a.n_boot)
                rows.append(dict(nhóm=g, n=len(keys), so_sánh=f'{v} − nat', chỉ_số=met, A=r['A'], B=r['B'], diff=r['diff'], lo=r['lo'], hi=r['hi']))
    nat = pd.DataFrame(rows)
    print('\n== Thiếu tự nhiên: giá của sự bền =='); print(nat.round(4).to_string(index=False))
    nat.to_csv(f'{a.out}/robust_natural.csv', index=False)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""pool_eval.py - Đánh giá pool (pool_hgb.py) so với HGB gộp và logistic nhân khẩu học; 3 tiêu chí dừng (notes/19 §4);
P3 có / không sửa prior (MĐ0, notes/20). Ghép cặp theo RID, bootstrap 2.000 lần, seed 0 (paired.py). Chỉ in số tổng hợp.

Tiêu chí DỪNG (ghi trước khi chạy ADNI):
  1. AUC pool_size − hgb ở nhóm thiếu ≥ 1 modality: cận dưới CI < −margin (--margin, mặc định 0,01 như notes/19)
  2. ECE pool_size − hgb (tất cả): CI > 0 (cận dưới > 0)
  3. Nhóm không có I và B: AUC pool_size − demo_lr: cận trên CI < 0
P3 (quần thể IGCB của test; trung bình seed mô hình × seed mô phỏng): chỉ số NLL (chính cho MĐ0), AUC, ECE.
  Sửa prior cho HGB gộp: HGB dùng class_weight='balanced' ⇒ prior nguồn ngầm theo pattern ∝ π_S(y|r) / π_S(y).

  python p2/_tools/pool_eval.py                                    (mặc định theo cây thư mục P2 v2)
"""
import argparse, glob, json, os, re, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paired  # noqa: E402
from paired import P, aligned, paired_diff, single_ci, boot_idx  # noqa: E402
import poolcore as pc  # noqa: E402

KAPPA = 50.0


def nll_boot(prob, y, idx):
    lp = np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1))
    return -lp[idx].mean(1)


paired.METRIC['nll'] = nll_boot


def load_preds(d, seeds, folds):
    parts = []
    for s in seeds:
        for f in folds:
            fn = f'{d}/seed{s}/fold{f}_preds.csv'
            if not os.path.exists(fn):
                return None
            parts.append(pd.read_csv(fn))
    df = pd.concat(parts)
    return df[df.pattern != 'none']


def natural(a):
    models = {}
    for name, d in [('hgb', f'{a.main}/hgb'), ('demo_lr', f'{a.main}/demo_lr')] + \
                   [(v, f'{a.pool}/{v}') for v in ('pool_size', 'pool_global', 'pool_w1', 'pool_size_free', 'pool_size_bal')]:
        df = load_preds(d, a.seeds, a.folds)
        if df is None:
            print(f'[bỏ qua] thiếu preds: {d}')
            continue
        models[name] = df
    ref = models['pool_size']
    pat = ref.drop_duplicates('RID').set_index('RID').pattern
    common = set(pat.index)
    for df in models.values():
        for _, g in df.groupby('seed'):
            common &= set(g.RID)
    if len(common) < len(pat):
        print(f'[chú ý] chỉ {len(common)}/{len(pat)} RID có ở mọi mô hình × seed (chạy chưa đủ fold?) - đánh giá trên phần chung')
    pat = pat[pat.index.isin(common)]
    groups = {'tất cả': pat.index, 'IGCB': pat.index[pat == 'IGCB'], 'thiếu ≥ 1': pat.index[pat != 'IGCB'],
              'không I, B': pat.index[~pat.str.contains('I') & ~pat.str.contains('B')]}
    rows = []
    for g, keys in groups.items():
        keys = np.sort(np.asarray(keys))
        al = aligned(models, keys)
        for m in models:
            r = dict(nhóm=g, n=len(keys), mô_hình=m)
            for met in ('auc', 'f1', 'ece', 'nll'):
                r[met] = paired.point(al[m], met)
            rows.append(r)
    tab = pd.DataFrame(rows)
    print('\n== Thiếu tự nhiên: chỉ số (trung bình seed) =='); print(tab.round(4).to_string(index=False))

    def diff(A, B, g, met):
        keys = np.sort(np.asarray(groups[g])); al = aligned({A: models[A], B: models[B]}, keys)
        return dict(so_sánh=f'{A} − {B}', nhóm=g, chỉ_số=met, **paired_diff(al[A], al[B], met, a.n_boot))
    cmp_ = [diff('pool_size', 'hgb', 'thiếu ≥ 1', 'auc'), diff('pool_size', 'hgb', 'tất cả', 'ece'),
            diff('pool_size', 'demo_lr', 'không I, B', 'auc'),
            diff('pool_size', 'hgb', 'tất cả', 'auc'), diff('pool_size', 'hgb', 'tất cả', 'nll'),
            diff('pool_size', 'hgb', 'IGCB', 'auc'), diff('pool_size_bal', 'hgb', 'thiếu ≥ 1', 'f1'),
            diff('pool_size', 'pool_w1', 'tất cả', 'nll'), diff('pool_size', 'pool_global', 'tất cả', 'nll'),
            diff('pool_size', 'pool_size_free', 'tất cả', 'nll'), diff('hgb', 'demo_lr', 'không I, B', 'auc')]
    cmp_ = pd.DataFrame(cmp_)
    print('\n== So sánh ghép cặp (hiệu [CI 95%]) =='); print(cmp_.round(4).to_string(index=False))
    c1, c2, c3 = cmp_.iloc[0], cmp_.iloc[1], cmp_.iloc[2]
    stop = {f'1. AUC thiếu ≥ 1: cận dưới < −{a.margin}': bool(c1.lo < -a.margin), '2. ECE: cận dưới > 0': bool(c2.lo > 0),
            '3. không I, B vs demo: cận trên < 0': bool(c3.hi < 0)}
    print('\n== Tiêu chí dừng =='); [print(f'  {k}: {"DỪNG" if v else "qua"}') for k, v in stop.items()]
    print('  ⇒', 'DỪNG (ít nhất một tiêu chí vi phạm)' if any(stop.values()) else 'QUA cả ba tiêu chí')
    return tab, cmp_, stop


def load_p3(d, seeds, folds):
    parts = []
    for s in seeds:
        for f in folds:
            fn = f'{d}/seed{s}/fold{f}_p3.csv'
            if not os.path.exists(fn):
                return None
            parts.append(pd.read_csv(fn, dtype={'r_new': str}).assign(seed=s, fold=f))
    return pd.concat(parts)


def hgb_corrected(a, hgb, ref):
    """Áp cùng phép sửa prior theo pattern cho HGB gộp (MĐ0 đúng cho mọi mô hình)."""
    hgb = hgb.merge(ref[['RID', 'scen', 'sim', 'seed', 'fold', 'r_new']], on=['RID', 'scen', 'sim', 'seed', 'fold'],
                    validate='one_to_one')
    out = {k: [] for k in ('hgb_em50', 'hgb_oracle')}
    for (s, f), g in hgb.groupby(['seed', 'fold']):
        ck = json.load(open(f'{a.pool}/pool_size/seed{s}/fold{f}_check.json'))
        marg = np.array(ck['log_marg'])
        src = {tuple(int(c) for c in k): pc.norm_log((np.array(v) - marg)[None])[0] for k, v in ck['src_prior'].items()}
        uni = np.log(np.full(3, 1 / 3))                                   # prior ngầm biên của mô hình cân bằng lớp
        for (_, _), h in g.groupby(['scen', 'sim']):
            lp = np.log(np.clip(h[P].values, 1e-12, 1)); y = h.y.values
            R = np.array([[int(c) for c in r] for r in h.r_new])
            em = pc.em_prior_shift(lp, R, src, uni, kappa=KAPPA)[0]
            orc = lp.copy(); keys = np.array([tuple(r) for r in R])
            for key in {tuple(k) for k in keys}:
                m = (keys == np.array(key)).all(1)
                c = np.bincount(y[m], minlength=3) + 1.0
                orc[m] = pc.norm_log(lp[m] - src.get(key, uni) + np.log(c / c.sum()))
            for name, L in (('hgb_em50', em), ('hgb_oracle', orc)):
                o = h[['RID', 'scen', 'sim', 'y', 'seed', 'fold']].copy()
                o[P] = np.exp(L); out[name].append(o)
    return {k: pd.concat(v) for k, v in out.items()}


def p3(a):
    mods = {v: load_p3(f'{a.pool}/{v}', a.seeds, a.folds)
            for v in ('pool_size', 'pool_size_free', 'pool_size_em50', 'pool_size_em0', 'pool_size_oracle')}
    hgb = load_p3(f'{a.p3tab}/hgb', a.seeds, a.folds)
    if hgb is None:
        print(f'\n[bỏ qua HGB P3] thiếu {a.p3tab}/hgb/seed*/fold*_p3.csv (chạy p3_tab.py --models hgb)')
    else:
        mods['hgb'] = hgb
        mods.update(hgb_corrected(a, hgb, mods['pool_size']))
    common = set(mods['pool_size'].RID)
    for df in mods.values():
        for _, g in df.groupby('seed'):
            common &= set(g.RID)
    rids = np.sort(np.array(sorted(common)))
    mods = {k: v[v.RID.isin(common)] for k, v in mods.items()}

    def lst(df, scen):
        g = df[df.scen == scen]
        out = []
        for (_, _), h in g.groupby(['seed', 'sim']):
            h = h.set_index('RID'); assert h.index.is_unique and len(h) == len(rids)
            h = h.loc[rids]; out.append((h[P].values.astype(float), h.y.values.astype(int)))
        return out
    scens = a.scen or list(dict.fromkeys(mods['pool_size'].scen))
    rows = []
    for sc in scens:
        for m, df in mods.items():
            L = lst(df, sc)
            rows.append(dict(kịch_bản=sc, mô_hình=m, **{k: paired.point(L, k) for k in ('nll', 'auc', 'ece')}))
    tab = pd.DataFrame(rows)
    print(f'\n== P3 (n = {len(rids)} người IGCB): NLL / AUC / ECE ==')
    for met in ('nll', 'auc', 'ece'):
        print(f'-- {met}'); print(tab.pivot(index='kịch_bản', columns='mô_hình', values=met).loc[scens].round(4).to_string())

    def diff(A, B, sc, met='nll'):
        la, lb = lst(mods[A], sc), lst(mods[B], sc)
        return dict(so_sánh=f'{A} − {B}', kịch_bản=sc, chỉ_số=met, **paired_diff(la, lb, met, a.n_boot))
    key = [s for s in ('base', 'mcar_B_0.5', 'mnary_B_0.5_b2', 'mnarx_B_0.5_b2') if s in scens]
    cmp_ = []
    for sc in key:
        cmp_.append(diff('pool_size_em50', 'pool_size', sc))              # lợi ích / chi phí của sửa prior không nhãn
        cmp_.append(diff('pool_size_oracle', 'pool_size', sc))            # cận trên
        if 'hgb' in mods:
            cmp_ += [diff('hgb_em50', 'hgb', sc), diff('pool_size', 'hgb', sc), diff('pool_size_em50', 'hgb_em50', sc),
                     diff('pool_size', 'hgb', sc, 'auc')]
    cmp_ = pd.DataFrame(cmp_)
    print('\n== P3: so sánh ghép cặp (hiệu [CI 95%]; NLL âm = tốt hơn) =='); print(cmp_.round(4).to_string(index=False))
    return tab, cmp_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', default='p2/v2/pool/runs')
    ap.add_argument('--main', default='p2/v2/runs/meds_none')
    ap.add_argument('--p3tab', default='p2/v2/p3/runs')
    ap.add_argument('--out', default='p2/v2/pool')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--scen', nargs='+', default=None)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--margin', type=float, default=0.01)
    ap.add_argument('--part', choices=['all', 'natural', 'p3'], default='all')
    a = ap.parse_args()
    if a.part in ('all', 'natural'):
        tab, cmp_, stop = natural(a)
        tab.to_csv(f'{a.out}/natural_metrics.csv', index=False); cmp_.to_csv(f'{a.out}/natural_paired.csv', index=False)
        json.dump(stop, open(f'{a.out}/stop_criteria.json', 'w'), indent=1, ensure_ascii=False)
    if a.part in ('all', 'p3'):
        tab, cmp_ = p3(a)
        tab.to_csv(f'{a.out}/p3_metrics.csv', index=False); cmp_.to_csv(f'{a.out}/p3_paired.csv', index=False)


if __name__ == '__main__':
    main()

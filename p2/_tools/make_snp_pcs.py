#!/usr/bin/env python3
"""make_snp_pcs.py - PCA của G-fix theo từng (seed, fold) P2, fit chỉ trên RID train của fold (không dùng nhãn).
Chạy MỘT lần trên Colab (cần anndata; G-fix nằm trên Drive), rồi chép thư mục đầu ra về máy cục bộ.
Mọi mô hình (HGB, MLP, Flex-MoE, UnCo-MoE) đọc cùng các file này => cùng một biểu diễn G.

  python make_snp_pcs.py --wdir p2/v2/w180 --splits p2/v2/splits \
      --h5ad Flex-MoE/data/adni/genomic/genomic_merged_fix.h5ad --out p2/v2/snp_pcs

Đầu ra: seed{s}_fold{f}.csv (index RID, G__SNP_PC1..K, chỉ RID có SNP), meta.json (md5 split, phương sai giải thích).
"""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

G_FIX_N_SNP = 34051  # notes/05 §4


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wdir', required=True)
    ap.add_argument('--splits', required=True)
    ap.add_argument('--h5ad', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-pc', type=int, default=32)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    a = ap.parse_args()
    import anndata
    ad = anndata.read_h5ad(a.h5ad)
    assert ad.n_vars == G_FIX_N_SNP, f'{ad.n_vars} SNP != {G_FIX_N_SNP}: đây không phải G-fix?'
    X = ad.X.toarray() if hasattr(ad.X, 'toarray') else np.asarray(ad.X)
    g = pd.read_csv(f'{a.wdir}/g_rids.csv', index_col='RID')
    p2r = {p: r for r, ps in g.PTIDs.items() for p in str(ps).split('|')}
    ptid = ad.obs_names.astype(str)
    rid = pd.Series([p2r.get(p) for p in ptid])
    # PTID không ánh xạ được qua ROSTER đã bị cohort.py loại (cohort_meta: G_ptid_unmapped). Ở dữ liệu 03/11/2026:
    # 5 mẫu 168_S_xxxx của ADNI3 set 2 (ROSTER chỉ có 068_S_xxxx cùng RID; nghi lỗi mã site, chưa kiểm chứng di truyền).
    unm = list(ptid[rid.isna().values])
    n_exp = json.load(open(f'{a.wdir}/cohort_meta.json')).get('G_ptid_unmapped')
    assert len(unm) == n_exp, f'{len(unm)} PTID không ánh xạ được, cohort_meta ghi {n_exp}: {unm[:10]}'
    if unm:
        print(f'Bỏ {len(unm)} mẫu không có trong ROSTER (đã biết từ cohort.py):', unm)
    keep0 = rid.notna().values
    X, rid = X[keep0], rid[keep0].reset_index(drop=True)
    rids = rid.astype(int).values
    assert len(set(rids)) == len(rids), 'RID lặp trong h5ad'
    assert set(rids) == set(g.index), 'Tập RID của h5ad khác g_rids.csv'
    co = pd.read_csv(f'{a.wdir}/cohort.csv', index_col='RID')
    keep = np.isin(rids, co.index[co.has_G_SNP].values)
    X, rids = X[keep].astype(np.float32), rids[keep]      # numpy thuần: pandas fillna trên 34k cột rất chậm
    nan = np.isnan(X)
    pos = {r: i for i, r in enumerate(rids)}
    os.makedirs(a.out, exist_ok=True)
    meta = dict(h5ad=a.h5ad, n_snp=int(ad.n_vars), n_pc=a.n_pc, n_rid=int(len(rids)), dropped_unmapped_ptid=unm, folds={},
                split_md5={s: md5(f'{a.splits}/p2_folds_seed{s}.json') for s in a.seeds})
    for s in a.seeds:
        for fd in json.load(open(f'{a.splits}/p2_folds_seed{s}.json'))['folds']:
            tr = np.array([pos[r] for r in fd['train'] if r in pos])
            mu = np.nanmean(X[tr], axis=0)                 # điền thiếu (0,2% ô) bằng mean train
            mu = np.where(np.isnan(mu), 0, mu)
            Xf = np.where(nan, mu[None, :], X)
            pca = PCA(a.n_pc, svd_solver='randomized', random_state=0).fit(Xf[tr])
            Z = pca.transform(Xf)
            out = pd.DataFrame(Z, index=pd.Index(rids, name='RID'),
                               columns=[f'G__SNP_PC{i + 1}' for i in range(a.n_pc)])
            out.to_csv(f'{a.out}/seed{s}_fold{fd["fold"]}.csv')
            meta['folds'][f'seed{s}_fold{fd["fold"]}'] = dict(
                n_train=int(len(tr)), evr_sum=float(pca.explained_variance_ratio_.sum()),
                evr_first5=[round(float(v), 4) for v in pca.explained_variance_ratio_[:5]])
            print(f'seed{s} fold{fd["fold"]}: train {len(tr)}, EVR {pca.explained_variance_ratio_.sum():.3f}', flush=True)
    json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1)
    print('Xong:', a.out)


if __name__ == '__main__':
    main()

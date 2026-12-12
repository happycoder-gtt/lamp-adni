#!/usr/bin/env python3
"""build_genomic.py - dựng modality G (genomic_merged_fix.h5ad) từ 5 gói PLINK của ADNI.

  Pipeline
          - lọc SNP bằng PLINK (--snps-only just-acgt) nên .bed/.bim luôn khớp nhau
          - chỉ giữ SNP autosome, có rsID, KHÔNG mơ hồ strand (A/T, C/G), có mặt ở CẢ 5 gói
          - đặt tọa độ theo gói GO/2 (hg19) bằng rsID, không cần liftOver
          - merge lần lượt; lệch allele -> lật strand; còn lệch -> loại
          - QC không dùng nhãn: --geno 0.05 --maf 0.01; LD pruning như bài (50 5 0.1)
  Người có mặt ở cả gói ADNI1 và gói ADNI3 được loại khỏi ADNI1 (tự phát hiện từ các file .fam).

Kiểm chứng: nếu có --apoeres, so genotype rs7412 (alen APOE e2) với kiểu gen trong APOERES
trước bước LD pruning. Đọc đúng phải khớp ~100%.

Ví dụ:
  python build_genomic.py --raw adni/genomic --work /tmp/gwork --plink plink --out genomic/genomic_merged_fix.h5ad --apoeres APOERES.csv
"""
import argparse, glob, json, os, shutil, subprocess, sys
import numpy as np
import pandas as pd

PACKS = [('ADNI_1', 'ADNI_cluster_01_forward_757LONI'),
         ('ADNI_2_1', 'ADNI_GO_2_Forward_Bin'),
         ('ADNI_2_2', 'ADNI_GO2_GWAS_2nd_orig_BIN'),
         ('ADNI_3_1', 'ADNI3_PLINK_Final'),
         ('ADNI_3_2', 'ADNI3_PLINK_FINAL_2nd')]
ACGT = ['A', 'C', 'G', 'T']
AMBIG = {('A', 'T'), ('T', 'A'), ('C', 'G'), ('G', 'C')}


# ----------------------------------------------------------------- tiện ích
def sh(cmd, allow_fail=False):
    print('$', cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    tail = '\n'.join((r.stdout + r.stderr).strip().splitlines()[-6:])
    if tail:
        print('   ' + tail.replace('\n', '\n   '), flush=True)
    if r.returncode and not allow_fail:
        sys.exit(f'Lệnh lỗi (exit {r.returncode}): {cmd}')
    return r.returncode


def find_pack(raw, base):
    hits = [p for p in glob.glob(os.path.join(raw, '**', base + '.bed'), recursive=True) if '__MACOSX' not in p]
    if len(hits) != 1:
        sys.exit(f'Không tìm thấy duy nhất {base}.bed trong {raw}: {hits}')
    return hits[0][:-4]


def copy_pack(src_prefix, dst_prefix):
    for ext in ('.bed', '.bim', '.fam'):
        shutil.copyfile(src_prefix + ext, dst_prefix + ext)


def read_bim(prefix):
    return pd.read_csv(prefix + '.bim', sep=r'\s+', header=None, dtype={0: str, 1: str, 4: str, 5: str})


def apoe_check(prefix, apoeres, tag):
    """So rs7412 với số alen e2 trong APOERES. Trả về dict kết quả."""
    from pandas_plink import read_plink1_bin
    if not apoeres:
        return None
    G = read_plink1_bin(prefix + '.bed', prefix + '.bim', prefix + '.fam', verbose=False)
    snp = list(G.snp.values)
    if 'rs7412' not in snp:
        print(f'[APOE {tag}] rs7412 không có trong dữ liệu'); return {'rs7412': 'absent'}
    g = pd.Series(G[:, snp.index('rs7412')].values.ravel(), index=G.iid.values).dropna()
    apo = pd.read_csv(apoeres)
    e2 = apo.set_index('PTID').GENOTYPE.dropna().astype(str).str.count('2')
    c = g.index.intersection(e2.index)
    m = max(float((g[c] == e2[c]).mean()), float(((2 - g[c]) == e2[c]).mean()))
    base = float((e2[c] == 0).mean())
    print(f'[APOE {tag}] n={len(c)}  rs7412 khớp APOERES = {m:.1%}  (mức nền nếu đoán "không e2" cho mọi người = {base:.1%})')
    return {'n': int(len(c)), 'concordance': m, 'baseline_no_e2': base}


def to_h5ad(prefix, out):
    """Như cell 14 của notebook (genotype -> AnnData), lưu float32 (0/1/2/NaN, không đổi giá trị)."""
    import anndata
    from pandas_plink import read_plink1_bin
    G = read_plink1_bin(prefix + '.bed', prefix + '.bim', prefix + '.fam', verbose=False)
    X = np.empty(G.shape, dtype=np.float32)               # đọc theo khối SNP để tránh tràn RAM
    step = 20000
    for j in range(0, G.shape[1], step):
        X[:, j:j + step] = G[:, j:j + step].values
    ad = anndata.AnnData(X=X, obs=pd.DataFrame(index=pd.Index(G.iid.values.astype(str), name='PTID')),
                         var=pd.DataFrame(index=pd.Index(G.snp.values.astype(str), name='SNP')))
    ad.obs['chip_missing_rate'] = np.isnan(X).mean(1)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    ad.write_h5ad(out)
    print(f'[h5ad] {out}: {ad.n_obs} subject x {ad.n_vars} SNP | tỷ lệ thiếu trung bình {np.isnan(X).mean():.1%}')
    return ad.n_obs, ad.n_vars, float(np.isnan(X).mean())


def merge_with_fallback(plink, base, others, out, tag, flip=False):
    """Merge lần lượt từng gói vào base. Lệch allele: (fix) lật strand rồi thử lại; còn lệch -> loại."""
    cur = base
    log = []
    for i, o in enumerate(others):
        nxt = f'{out}_m{i}'
        if sh(f'{plink} --bfile {cur} --bmerge {o}.bed {o}.bim {o}.fam --make-bed --allow-no-sex --out {nxt}', allow_fail=True):
            miss = f'{nxt}-merge.missnp'
            if not os.path.exists(miss):
                sys.exit(f'Merge lỗi nhưng không có {miss}; xem {nxt}.log')
            n1 = sum(1 for _ in open(miss))
            if flip:
                sh(f'{plink} --bfile {o} --flip {miss} --make-bed --allow-no-sex --out {o}_flip')
                o = o + '_flip'
                if sh(f'{plink} --bfile {cur} --bmerge {o}.bed {o}.bim {o}.fam --make-bed --allow-no-sex --out {nxt}', allow_fail=True) == 0:
                    log.append(f'{o}: lật strand {n1} SNP'); cur = nxt; continue
                miss2 = f'{nxt}-merge.missnp'; n2 = sum(1 for _ in open(miss2))
            else:
                miss2, n2 = miss, n1
            sh(f'{plink} --bfile {cur} --exclude {miss2} --make-bed --allow-no-sex --out {cur}_x{i}'); cur = f'{cur}_x{i}'
            sh(f'{plink} --bfile {o} --exclude {miss2} --make-bed --allow-no-sex --out {o}_x{i}'); o = f'{o}_x{i}'
            sh(f'{plink} --bfile {cur} --bmerge {o}.bed {o}.bim {o}.fam --make-bed --allow-no-sex --out {nxt}')
            log.append(f'{o}: lệch allele {n1} SNP' + (f', sau lật strand còn {n2} -> loại' if flip else ' -> loại (notebook không xử lý)'))
        cur = nxt
    print(f'[merge {tag}]', '; '.join(log) if log else 'không có lệch allele')
    return cur, log


# ----------------------------------------------------------------- FIX
def run_fix(a):
    W = os.path.join(a.work, 'fix'); os.makedirs(W, exist_ok=True); os.chdir(W)
    fam1 = pd.read_csv(find_pack(a.raw, PACKS[0][1]) + '.fam', sep=r'\s+', header=None)
    iid3 = set()
    for _, base in PACKS[3:]:
        iid3 |= set(pd.read_csv(find_pack(a.raw, base) + '.fam', sep=r'\s+', header=None)[1].astype(str))
    dup = fam1[fam1[1].astype(str).isin(iid3)]
    print(f'[fix] {len(dup)} người có ở cả ADNI1 và ADNI3 -> loại khỏi ADNI1')
    with open('dup_adni1.txt', 'w') as f:
        f.writelines(f'{fid} {iid}\n' for fid, iid in dup[[0, 1]].values)
    # 1. lọc SNP bằng PLINK (giữ .bed/.bim khớp nhau)
    for name, base in PACKS:
        extra = '--remove dup_adni1.txt' if name == 'ADNI_1' else ''
        sh(f'{a.plink} --bfile {find_pack(a.raw, base)} --snps-only just-acgt --chr 1-22 {extra} --make-bed --allow-no-sex --out {name}_s1')
    # 2. SNP có rsID, không mơ hồ strand, không trùng ID, có ở cả 5 gói
    keep = None
    for name, _ in PACKS:
        b = read_bim(f'{name}_s1')
        ok = b[1].str.startswith('rs') & ~b[[4, 5]].apply(tuple, axis=1).isin(AMBIG) & ~b[1].duplicated(keep=False)
        ids = set(b.loc[ok, 1])
        keep = ids if keep is None else keep & ids
    # tọa độ chuẩn = gói GO/2 sets 1-9 (hg19); loại SNP đổi nhiễm sắc thể giữa build của ADNI1
    ref = read_bim('ADNI_2_1_s1').set_index(1)
    b1 = read_bim('ADNI_1_s1').set_index(1)
    same_chr = [s for s in keep if b1.at[s, 0] == ref.at[s, 0]]
    print(f'[fix] SNP chung 5 gói (rsID, không mơ hồ strand): {len(keep)}; cùng NST giữa build: {len(same_chr)}')
    keep = sorted(same_chr)
    pd.Series(keep).to_csv('keep_snps.txt', index=False, header=False)
    for name, _ in PACKS:
        sh(f'{a.plink} --bfile {name}_s1 --extract keep_snps.txt --make-bed --allow-no-sex --out {name}_s2')
        b = read_bim(f'{name}_s2')                          # chỉ sửa cột NST/vị trí, giữ thứ tự dòng -> .bed vẫn khớp
        b[0] = ref.loc[b[1], 0].values; b[3] = ref.loc[b[1], 3].values
        b.to_csv(f'{name}_s2.bim', sep='\t', header=False, index=False)
        sh(f'{a.plink} --bfile {name}_s2 --make-bed --allow-no-sex --out {name}_s3')   # sắp xếp lại theo vị trí
    merged, mlog = merge_with_fallback(a.plink, 'ADNI_2_1_s3', ['ADNI_1_s3', 'ADNI_2_2_s3', 'ADNI_3_1_s3', 'ADNI_3_2_s3'],
                                       'ADNI_merged', 'fix', flip=True)
    apo = apoe_check(merged, a.apoeres, 'fix, trước LD pruning')
    sh(f'{a.plink} --bfile {merged} --geno 0.05 --maf 0.01 --make-bed --allow-no-sex --out ADNI_qc')
    sh(f'{a.plink} --bfile ADNI_qc --indep-pairwise 50 5 0.1 --allow-no-sex --out ADNI_qc_pruned')
    sh(f'{a.plink} --bfile ADNI_qc --extract ADNI_qc_pruned.prune.in --make-bed --allow-no-sex --out ADNI_final')
    return os.path.join(W, 'ADNI_final'), mlog, apo


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True, help='thư mục chứa 5 gói PLINK gốc (tìm đệ quy)')
    ap.add_argument('--work', default='/content/gwork')
    ap.add_argument('--plink', default='plink')
    ap.add_argument('--apoeres', default=None)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    a.raw, a.out = os.path.abspath(a.raw), os.path.abspath(a.out)
    a.apoeres = os.path.abspath(a.apoeres) if a.apoeres else None
    final, mlog, apo = run_fix(a)
    n, m, miss = to_h5ad(final, a.out)
    meta = dict(mode='fix', n_subject=n, n_snp=m, mean_missing=miss, merge_log=mlog, apoe_check=apo)
    json.dump(meta, open(a.out.replace('.h5ad', '_meta.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(meta, indent=1, ensure_ascii=False))

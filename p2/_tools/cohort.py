#!/usr/bin/env python3
"""cohort.py - Cohort P2 (UnCo-MoE / ADNI): một hàng mỗi RID tại baseline.

Đặc tả: notes/06 §4.1-4.2 + quyết định 20/11/2026:
  Q1 QC ảnh : giữ dòng chưa QC / Pass / Partial; loại OVERALLQC in {Fail, Hippocampus Only}
  Q2 MEDHIST: không dùng ở bản chính (--with-medhist để tạo biến thể độ nhạy)
  Q3 APOE   : v1 thuộc G (has_G = SNP ∪ APOE); v2 (mặc định, 20/11) G = chỉ SNP, APOE thuộc C; B = chỉ CSF
  Q4 cửa sổ : chính ±180 ngày; độ nhạy ±90 / ±365 (chạy lại với --win)

Không đọc/ghi gì ngoài <data>/adni (chỉ đọc) và --out.
Đầu ra (trong --out):
  cohort.csv                 1 hàng/RID: nhãn, phase, ngày bl, has_*, pattern, gap, metadata, covariate
  features_I.csv             ROI ST* (thô, chưa chuẩn hóa)          index RID, chỉ RID has_I
  features_C.csv             PTDEMOG+NEUROEXM+VITALS (+MEDHIST)       index RID, chỉ RID has_C
  features_C_meds_long.csv   RECCMEDS dạng dài (RID, thuốc, cờ thuốc AD, cờ lý do nhận thức)
  features_C_spec.csv        loại biến (categorical/continuous) theo DATADIC
  features_B.csv             ABETA40, ABETA42, TAU, PTAU                index RID, chỉ RID has_B_CSF
  features_G_apoe.csv        số alen e4, e2                             index RID
  g_rids.csv                 RID có SNP trong G-fix (+ gói chip, chỉ là metadata)
  pattern_by_label.csv, pattern_by_label_phase.csv, pattern_snpdef_by_label.csv
  cohort_meta.json           tham số, số đếm, kiểm tra, md5 file đầu vào
"""
import argparse, glob, hashlib, json, os, re, sys
import numpy as np
import pandas as pd

EXPECTED = {'n': 2958, 'CN': 1203, 'MCI': 1292, 'Dementia': 463}
LABELS = {1: 'CN', 2: 'MCI', 3: 'Dementia'}

# Cột hành chính / thời gian: không bao giờ vào đặc trưng
ADMIN = {'PHASE', 'PTID', 'RID', 'VISCODE', 'VISCODE2', 'ID', 'SITEID', 'SOURCE', 'RECNO',
         'DD_CRF_VERSION_LABEL', 'LANGUAGE_CODE', 'HAS_QC_ERROR', 'update_stamp', 'UPDATE_STAMP',
         'BATCH', 'COMMENT', 'PTSOURCE', 'MHSOURCE', 'IMAGEUID', 'FIELD_STRENGTH', 'FSVER', 'STATUS'}
ADMIN_RE = re.compile(r'DATE|STAMP', re.I)
DEMOG_DROP = {'PTCOGBEG', 'PTADDX', 'PTADBEG', 'PTDOB', 'PTDOBYY', 'PTRTYR'}  # PTRTYR -> C_DEM__YRS_RETIRED
BANNED = ['MMSE', 'CDR', 'ADAS', 'MOCA', 'LDEL', 'LIMM', 'DX', 'DIAG', 'PTCOGBEG', 'PTADDX', 'PTADBEG']
QC_EXCLUDE = {'Fail', 'Hippocampus Only'}
CSF = ['ABETA40', 'ABETA42', 'TAU', 'PTAU']
AD_MED_RE = re.compile(r'donepezil|aricept|rivastigmin|exelon|galantamin|razadyne|reminyl|memantin|namenda|'
                       r'namzaric|aducanumab|aduhelm|lecanemab|leqembi|donanemab|kisunla', re.I)
COG_REASON_RE = re.compile(r'alzheimer|memory|dementia|cognit|\bmci\b|\bad\b', re.I)
G_PACKS = {'ADNI1': 'genomic/ADNI_1_GWAS_Plink/ADNI_cluster_01_forward_757LONI.fam',
           'GO2_1-9': 'genomic/ADNI_GO2_sets1-9/ADNI_GO_2_Forward_Bin.fam',
           'GO2_10-15': 'genomic/ADNI_GO2_sets10-15/ADNI_GO2_GWAS_2nd_orig_BIN.fam',
           'ADNI3_1': 'genomic/ADNI3_set1/ADNI3_PLINK_Final.fam',
           'ADNI3_2': 'genomic/PLINKFinal_ADNI_20231107/PLINK_Final/ADNI3_PLINK_FINAL_2nd.fam'}
G_FIX_N_SUBJECTS = 2203  # notes/05 §4: G-fix 2.203 subject


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


class Inputs:
    def __init__(self, root):
        self.root, self.files = os.path.join(root, 'adni'), {}

    def path(self, pattern):
        fs = [f for f in sorted(glob.glob(os.path.join(self.root, pattern), recursive=True)) if '__MACOSX' not in f]
        assert len(fs) == 1, f'{pattern}: {fs}'
        self.files[os.path.relpath(fs[0], self.root)] = None
        return fs[0]

    def csv(self, pattern):
        return pd.read_csv(self.path(pattern), low_memory=False)


def neg_to_nan(df, cols):
    """ADNI: -1 = not done, -4 = not applicable/missing."""
    for c in cols:
        if pd.api.types.is_numeric_dtype(df[c]):
            df.loc[df[c].isin([-1, -4]), c] = np.nan
    return df


def nearest(df, date_col, bl, win, extra_sort=()):
    """Bản ghi gần ngày bl nhất trong ±win ngày. Hòa khoảng cách: ưu tiên trước bl, rồi extra_sort."""
    d = df.copy()
    d['_date'] = pd.to_datetime(d[date_col], errors='coerce')
    d = d.dropna(subset=['_date']).merge(bl[['RID', 'BL_DATE']], on='RID', how='inner')
    d['gap_days'] = (d['_date'] - d['BL_DATE']).dt.days
    d['_abs'] = d['gap_days'].abs()
    d = d[d['_abs'] <= win]
    d = d.sort_values(['RID', '_abs', 'gap_days', *extra_sort], kind='mergesort')
    first_abs = d.groupby('RID')['_abs'].transform('min')
    n_tie = int((d[d['_abs'] == first_abs].groupby('RID').size() > 1).sum())
    return d.drop_duplicates('RID').set_index('RID'), n_tie


def gap_stats(s):
    s = s.dropna().abs()
    return dict(n=int(s.size), median=float(s.median()) if s.size else None,
                p90=float(s.quantile(.9)) if s.size else None, max=float(s.max()) if s.size else None)


def build(data_root, win, with_medhist=False, apoe_in='C'):
    inp = Inputs(data_root)
    meta = dict(window_days=win, with_medhist=with_medhist, ties={}, gaps={}, notes=[])

    # ---------- baseline + nhãn ----------
    dx = inp.csv('labels/DXSUM_*.csv')
    bl = dx[dx.VISCODE2 == 'bl']
    meta['n_bl_rows_all'] = int(len(bl))
    meta['n_team_dropped'] = int((bl.PHASE == 'TEAM').sum())
    bl = bl[(bl.PHASE != 'TEAM') & bl.DIAGNOSIS.isin([1, 2, 3])].copy()
    assert bl.RID.is_unique
    bl['BL_DATE'] = pd.to_datetime(bl.EXAMDATE, errors='coerce')
    bl['BL_DATE_SRC'] = np.where(bl.BL_DATE.notna(), 'DXSUM', 'REGISTRY')
    rg = inp.csv('labels/REGISTRY_*.csv')
    rg_bl = (rg[rg.VISCODE2 == 'bl'].assign(_d=lambda x: pd.to_datetime(x.EXAMDATE, errors='coerce'))
             .groupby('RID')['_d'].min())
    bl['BL_DATE'] = bl.BL_DATE.fillna(bl.RID.map(rg_bl))
    assert bl.BL_DATE.notna().all(), 'Còn RID thiếu ngày baseline'
    meta['n_bl_date_from_registry'] = int((bl.BL_DATE_SRC == 'REGISTRY').sum())
    co = bl[['RID', 'PTID', 'PHASE', 'DIAGNOSIS', 'BL_DATE', 'BL_DATE_SRC']].rename(columns={'PHASE': 'phase'})
    co['DIAGNOSIS'] = co.DIAGNOSIS.astype(int)
    co['label'] = co.DIAGNOSIS.map(LABELS)
    co['y'] = co.DIAGNOSIS - 1
    co = co.set_index('RID').sort_index()
    blk = co.reset_index()[['RID', 'BL_DATE']]

    # ---------- I: UCSFFSX7 ----------
    im = inp.csv('image/UCSFFSX7_*.csv')
    st = [c for c in im.columns if c.startswith('ST') and c != 'STATUS']
    meta['I_qc_all_rows'] = im.OVERALLQC.fillna('unreviewed').value_counts().to_dict()
    im = im[~im.OVERALLQC.isin(QC_EXCLUDE)]
    im = im[im[st].notna().any(axis=1)].copy()
    im['_qcrank'] = im.OVERALLQC.map({'Pass': 0, 'Partial': 1}).fillna(2)
    imn, meta['ties']['I'] = nearest(im, 'EXAMDATE', blk, win, extra_sort=('_qcrank', 'IMAGEUID'))
    co['has_I'] = co.index.isin(imn.index)
    co['I_gap'] = imn.gap_days
    co['I_IMAGEUID'] = imn.IMAGEUID
    co['I_FSVER'] = imn.FSVER
    co['I_FIELD'] = imn.FIELD_STRENGTH
    co['I_QC'] = imn.OVERALLQC.fillna('unreviewed')
    fI = imn[st].copy()
    fI.columns = [f'I__{c}' for c in st]

    # ---------- C: PTDEMOG, NEUROEXM, VITALS, (MEDHIST), RECCMEDS ----------
    c_tabs = ['PTDEMOG', 'NEUROEXM', 'VITALS'] + (['MEDHIST'] if with_medhist else [])
    short = {'PTDEMOG': 'DEM', 'NEUROEXM': 'NEU', 'VITALS': 'VIT', 'MEDHIST': 'MH', 'RECCMEDS': 'MED'}
    fC_parts, spec = [], []
    for t in c_tabs:
        df = inp.csv(f'clinical/{t}_Tables_*/All_Subjects_{t}_*.csv')
        dd = inp.csv(f'clinical/{t}_Tables_*/DATADIC_*.csv')
        feat = [c for c in df.columns if c not in ADMIN and not ADMIN_RE.search(c) and c not in DEMOG_DROP]
        dropped_text = [c for c in feat if not pd.api.types.is_numeric_dtype(df[c])]
        feat = [c for c in feat if c not in dropped_text]
        df = neg_to_nan(df, feat)
        if t == 'VITALS':  # quy về kg, cm, độ C rồi bỏ cột đơn vị (tỷ lệ đơn vị khác nhau theo phase)
            df.loc[df.VSWTUNIT == 1, 'VSWEIGHT'] *= 0.45359237
            df.loc[df.VSHTUNIT == 1, 'VSHEIGHT'] *= 2.54
            df.loc[df.VSTMPUNT == 1, 'VSTEMP'] = (df.loc[df.VSTMPUNT == 1, 'VSTEMP'] - 32) * 5 / 9
            for c, u in [('VSWEIGHT', 'VSWTUNIT'), ('VSHEIGHT', 'VSHTUNIT'), ('VSTEMP', 'VSTMPUNT')]:
                df.loc[df[u].isna(), c] = np.nan
            feat = [c for c in feat if c not in ('VSWTUNIT', 'VSHTUNIT', 'VSTMPUNT', 'VSHGTSC')]
        keep_extra = ['PTDOB', 'PTRTYR'] if t == 'PTDEMOG' else []
        df = df[df[feat].notna().any(axis=1)]
        n_, meta['ties'][t] = nearest(df[['RID', 'VISDATE', *feat, *keep_extra]], 'VISDATE', blk, win)
        s = short[t]
        co[f'has_C_{s}'] = co.index.isin(n_.index)
        co[f'C_{s}_gap'] = n_.gap_days
        part = n_[feat].copy()
        if t == 'PTDEMOG':
            dob = pd.to_datetime(n_.PTDOB, format='%m/%Y', errors='coerce') + pd.Timedelta(days=14)
            part['AGE'] = (co.loc[n_.index, 'BL_DATE'] - dob).dt.days / 365.25
            ry = neg_to_nan(n_[['PTRTYR']].copy(), ['PTRTYR']).PTRTYR
            part['YRS_RETIRED'] = co.loc[n_.index, 'BL_DATE'].dt.year - ry
        part.columns = [f'C_{s}__{c}' for c in part.columns]
        fC_parts.append(part)
        codes = dd.drop_duplicates('FLDNAME').set_index('FLDNAME').CODE.astype(str)
        for c in part.columns:
            raw = c.split('__', 1)[1]
            cat = bool(re.search(r'\d+\s*=', codes.get(raw, ''))) and raw not in ('PTEDUCAT',)
            spec.append(dict(col=c, table=t, type='categorical' if cat else 'continuous'))
        meta.setdefault('C_dropped_text_cols', {})[t] = dropped_text
    # RECCMEDS: lấy toàn bộ dòng của lần khám gần bl nhất
    md = inp.csv('clinical/RECCMEDS_Tables_*/All_Subjects_RECCMEDS_*.csv')
    vis = md[['RID', 'VISDATE']].drop_duplicates()
    vn, meta['ties']['RECCMEDS'] = nearest(vis, 'VISDATE', blk, win)
    med = md.merge(vn[['VISDATE']].reset_index(), on=['RID', 'VISDATE'], how='inner')
    med['CMMED_norm'] = med.CMMED.astype(str).str.lower().str.strip().str.replace(r'\s+', ' ', regex=True)
    med['is_AD_med'] = med.CMMED.astype(str).str.contains(AD_MED_RE) | med.CMMEDO.astype(str).str.contains(AD_MED_RE)
    med['is_cog_reason'] = med.CMREASON.astype(str).str.contains(COG_REASON_RE) | \
        med.CMREASONO.astype(str).str.contains(COG_REASON_RE)
    meds_long = med[['RID', 'VISDATE', 'CMMED', 'CMMED_norm', 'is_AD_med', 'is_cog_reason']]
    co['has_C_MED'] = co.index.isin(vn.index)
    co['C_MED_gap'] = vn.gap_days
    sub = [f'has_C_{short[t]}' for t in c_tabs] + ['has_C_MED']
    co['has_C'] = co[sub].any(axis=1)
    fC = pd.concat(fC_parts, axis=1).reindex(co.index[co.has_C])

    # ---------- B: CSF Elecsys ----------
    cs = inp.csv('biospecimen/UPENNBIOMK_ROCHE_ELECSYS_Tables_*/All_Subjects_*.csv')
    cs = cs[cs[['ABETA42', 'TAU', 'PTAU']].notna().any(axis=1)]
    csn, meta['ties']['CSF'] = nearest(cs, 'EXAMDATE', blk, win)
    co['has_B'] = co.index.isin(csn.index)
    co['B_gap'] = csn.gap_days
    fB = csn[CSF].copy()
    fB.columns = [f'B__{c}' for c in CSF]

    # ---------- G: SNP (G-fix subject set) + APOE ----------
    ro = inp.csv('labels/ROSTER_*.csv')
    assert (ro.groupby('PTID').RID.nunique() <= 1).all(), 'PTID->RID không 1-1'
    p2r = ro.drop_duplicates('PTID').set_index('PTID').RID
    rows = []
    for pack, rel in G_PACKS.items():
        fam = pd.read_csv(inp.path(rel), sep=r'\s+', header=None)
        rows += [(iid, pack) for iid in fam[1].astype(str)]
    g = pd.DataFrame(rows, columns=['PTID', 'chip'])
    g = g.groupby('PTID').chip.agg('+'.join).reset_index()
    assert len(g) == G_FIX_N_SUBJECTS, f'Số PTID gen {len(g)} != {G_FIX_N_SUBJECTS}'
    g['RID'] = g.PTID.map(p2r)
    meta['G_ptid_unmapped'] = int(g.RID.isna().sum())
    g = g.dropna(subset=['RID']).astype({'RID': int})
    g_r = g.groupby('RID').agg(PTIDs=('PTID', '|'.join), chip=('chip', '+'.join))
    co['has_G_SNP'] = co.index.isin(g_r.index)
    co['G_chip'] = g_r.chip
    ap = inp.csv('biospecimen/APOERES_Tables_*/All_Subjects_APOERES_*.csv')
    ap = ap[ap.GENOTYPE.notna() & (ap.PHASE != 'TEAM')].drop_duplicates('RID').set_index('RID')
    fG = pd.DataFrame({'G__APOE_E4': ap.GENOTYPE.str.count('4'), 'G__APOE_E2': ap.GENOTYPE.str.count('2')})
    co['has_G_APOE'] = co.index.isin(fG.index)
    co['has_C_tables'] = co.has_C
    if apoe_in == 'G':   # v1: G = SNP ∪ APOE
        co['has_G'] = co.has_G_SNP | co.has_G_APOE
    else:                # v2 (20/11): G = chỉ SNP; APOE là yếu tố nền, thuộc C
        co['has_G'] = co.has_G_SNP
        co['has_C'] = co.has_C_tables | co.has_G_APOE
    meta['apoe_in'] = apoe_in
    fG = fG.reindex(co.index[co.has_G_APOE])

    # ---------- covariate nhân khẩu học (không phụ thuộc cửa sổ; cho probe + baseline) ----------
    dm = inp.csv('clinical/PTDEMOG_Tables_*/All_Subjects_PTDEMOG_*.csv')
    dm = neg_to_nan(dm, ['PTGENDER', 'PTEDUCAT'])
    dm['_dob'] = pd.to_datetime(dm.PTDOB, format='%m/%Y', errors='coerce')
    dm = dm.sort_values(['RID', 'VISDATE'])
    cov = dm.groupby('RID').agg(SEX=('PTGENDER', 'first'), EDUC=('PTEDUCAT', 'first'), DOB=('_dob', 'first'))
    co['cov_SEX'] = cov.SEX
    co['cov_EDUC'] = cov.EDUC
    co['cov_AGE'] = (co.BL_DATE - (cov.DOB.reindex(co.index) + pd.Timedelta(days=14))).dt.days / 365.25

    # ---------- pattern ----------
    def pat(r, cols):
        return ''.join(m for m, c in zip('IGCB', cols) if r[c]) or 'none'
    co['pattern'] = co.apply(pat, axis=1, cols=['has_I', 'has_G', 'has_C', 'has_B'])
    co['pattern_snpdef'] = co.apply(pat, axis=1, cols=['has_I', 'has_G_SNP', 'has_C', 'has_B'])
    co['G_any'] = co.has_G_SNP | co.has_G_APOE
    co['pattern_apoeG'] = co.apply(pat, axis=1, cols=['has_I', 'G_any', 'has_C_tables', 'has_B'])  # định nghĩa v1
    co['n_mod'] = co[['has_I', 'has_G', 'has_C', 'has_B']].sum(axis=1)

    # ---------- kiểm tra ----------
    feats = list(fI.columns) + list(fC.columns) + list(fB.columns) + list(fG.columns)
    bad = [c for c in feats if any(b in c.upper().split('__', 1)[-1] for b in BANNED)]
    assert not bad, f'Cột cấm: {bad}'
    adm = [c for c in feats if c.split('__', 1)[-1] in ADMIN or ADMIN_RE.search(c.split('__', 1)[-1])]
    assert not adm, f'Cột hành chính: {adm}'
    assert co.index.is_unique
    for k in ['I_gap', 'C_DEM_gap', 'C_NEU_gap', 'C_VIT_gap', 'C_MED_gap', 'B_gap'] + \
            (['C_MH_gap'] if with_medhist else []):
        assert (co[k].dropna().abs() <= win).all(), k
        meta['gaps'][k] = gap_stats(co[k])
    counts = co.label.value_counts().to_dict()
    meta['counts'] = dict(n=int(len(co)), **{k: int(v) for k, v in counts.items()})
    meta['matches_expected'] = meta['counts'] == EXPECTED
    meta['has'] = {c: int(co[c].sum()) for c in co.columns if c.startswith('has_')}
    meta['n_features'] = dict(I=fI.shape[1], C=fC.shape[1], B=fB.shape[1], G_apoe=fG.shape[1])
    meta['I_qc_in_cohort'] = co.loc[co.has_I, 'I_QC'].value_counts().to_dict()
    meta['I_fsver_by_phase'] = pd.crosstab(co.phase, co.I_FSVER).to_dict()
    meta['B_ABETA40_missing_by_phase'] = fB.join(co.phase).groupby('phase')['B__ABETA40'] \
        .apply(lambda s: round(float(s.isna().mean()), 3)).to_dict()
    meta['meds'] = dict(rows=int(len(meds_long)),
                        rid_AD_med_by_label=meds_long[meds_long.is_AD_med].RID.drop_duplicates()
                        .map(co.label).value_counts().to_dict(),
                        rid_cog_reason_by_label=meds_long[meds_long.is_cog_reason].RID.drop_duplicates()
                        .map(co.label).value_counts().to_dict())
    meta['cov_missing'] = co[['cov_AGE', 'cov_SEX', 'cov_EDUC']].isna().sum().to_dict()
    meta['input_md5'] = {f: md5(os.path.join(inp.root, f)) for f in inp.files}
    return dict(cohort=co, I=fI, C=fC, C_spec=pd.DataFrame(spec), meds=meds_long, B=fB, G_apoe=fG,
                g_rids=g_r), meta


def tables(co):
    order = ['CN', 'MCI', 'Dementia']
    t1 = pd.crosstab(co.pattern, co.label, margins=True, margins_name='Total')[order + ['Total']]
    t1['flag_n<30'] = t1.Total < 30
    t2 = (co.groupby(['pattern', 'phase', 'label']).size().unstack('label', fill_value=0)
          .reindex(columns=order, fill_value=0))
    t2['Total'] = t2.sum(axis=1)
    t3 = pd.crosstab(co.pattern_snpdef, co.label, margins=True, margins_name='Total')[order + ['Total']]
    return t1, t2, t3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='thư mục chứa adni/')
    ap.add_argument('--win', type=int, default=180)
    ap.add_argument('--with-medhist', action='store_true')
    ap.add_argument('--apoe-in', choices=['G', 'C'], default='C', help='v1 = G, v2 (mặc định) = C')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    assert not out.startswith(os.path.abspath(os.path.join(a.data, 'adni'))), 'Không ghi vào adni/'
    os.makedirs(out, exist_ok=True)
    res, meta = build(a.data, a.win, a.with_medhist, a.apoe_in)
    co = res['cohort']
    co.to_csv(f'{out}/cohort.csv', date_format='%Y-%m-%d')
    res['I'].to_csv(f'{out}/features_I.csv')
    res['C'].to_csv(f'{out}/features_C.csv')
    res['C_spec'].to_csv(f'{out}/features_C_spec.csv', index=False)
    res['meds'].to_csv(f'{out}/features_C_meds_long.csv', index=False)
    res['B'].to_csv(f'{out}/features_B.csv')
    res['G_apoe'].to_csv(f'{out}/features_G_apoe.csv')
    res['g_rids'].to_csv(f'{out}/g_rids.csv')
    t1, t2, t3 = tables(co)
    t1.to_csv(f'{out}/pattern_by_label.csv')
    t2.to_csv(f'{out}/pattern_by_label_phase.csv')
    t3.to_csv(f'{out}/pattern_snpdef_by_label.csv')
    meta['script'] = os.path.abspath(__file__)
    meta['versions'] = dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__)
    json.dump(meta, open(f'{out}/cohort_meta.json', 'w'), indent=1, default=str, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ['counts', 'matches_expected', 'has', 'n_features', 'ties']},
                     ensure_ascii=False))
    print(t1.to_string())


if __name__ == '__main__':
    main()

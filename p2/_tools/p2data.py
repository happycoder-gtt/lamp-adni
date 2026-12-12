"""p2data.py - Nạp dữ liệu P2 và tiền xử lý theo fold (notes/07 §8).

Nguyên tắc:
  * Thiếu cấp modality -> giữ subject, khối = 0, mask = 0 (mô hình xử lý qua mask).
  * Thiếu cấp cột trong modality đã có -> cột thiếu > MAX_COL_MISSING (tính trên subject có modality đó
    trong fold train) bị bỏ; phần còn lại điền median (liên tục) / toàn 0 (phân loại). Không có cờ thiếu cấp cột.
  * Mọi thống kê (cột bị bỏ, median, mean/std, mức one-hot, top-K thuốc) chỉ fit trên RID train.

Dùng:
    d = P2Data('p2/w180', meds_variant='noAD')
    fp = FoldPreprocessor(d).fit(train_rids)
    X, M = fp.transform(rids)            # X: dict mod -> (n, d_m) float32; M: (n, 4) int mask theo MODS
    Xc, names = fp.concat(rids)          # nối I|G|C|B (+ mask nếu with_mask)
"""
import json, os
import numpy as np
import pandas as pd

MODS = ['I', 'G', 'C', 'B']
PHASES = ['ADNI1', 'ADNIGO', 'ADNI2', 'ADNI3', 'ADNI4']
DEM_CAT = ['PTGENDER', 'PTHAND', 'PTMARRY', 'PTETHCAT', 'PTHOME', 'PTNOTRT']
DEM_CONT = ['AGE', 'PTEDUCAT']
VIT_CONT = ['VSWEIGHT', 'VSHEIGHT', 'VSBPSYS', 'VSBPDIA', 'VSPULSE', 'VSRESP', 'VSTEMP']  # VSTMPSRC = metadata đo, bỏ
CSF_KEEP = ['ABETA42', 'TAU', 'PTAU']                                                   # ABETA40 bỏ (notes/07 §7)
BANNED = ['MMSE', 'CDR', 'ADAS', 'MOCA', 'LDEL', 'LIMM', 'DX', 'DIAG', 'PTCOGBEG', 'PTADDX', 'PTADBEG',
          'FSVER', 'FIELD', 'PHASE', 'SITE', 'DATE', 'VISCODE', 'ABETA40', 'VSTMPSRC', 'PTWORK']
MAX_COL_MISSING = 0.30
AD_MED_RE2 = (r'donep|donap|aricep|arecep|rivast|exelon|galant|razadyne|reminyl|memant|namen|named|namzar|'
              r'aduhelm|aducan|leqembi|lecanem|kisunla|donanem')


def check_banned(names):
    bad = [n for n in names if any(b in n.upper().split('__', 1)[-1] for b in BANNED)]
    assert not bad, f'Cột cấm trong đặc trưng: {bad}'


class P2Data:
    def __init__(self, wdir, meds_variant='noAD', with_medhist=False):
        assert meds_variant in ('noAD', 'full', 'none')
        self.wdir, self.meds_variant = wdir, meds_variant
        co = pd.read_csv(f'{wdir}/cohort.csv', index_col='RID')
        self.co = co
        self.y = co.y.astype(int)
        self.mask = pd.DataFrame({m: co[f'has_{m}'].astype(int) for m in MODS}, index=co.index)

        I = pd.read_csv(f'{wdir}/features_I.csv', index_col='RID')
        C = pd.read_csv(f'{wdir}/features_C.csv', index_col='RID')
        B = pd.read_csv(f'{wdir}/features_B.csv', index_col='RID')
        G = pd.read_csv(f'{wdir}/features_G_apoe.csv', index_col='RID')

        c_cols = [f'C_DEM__{c}' for c in DEM_CAT + DEM_CONT] + \
                 [c for c in C.columns if c.startswith('C_NEU__')] + [f'C_VIT__{c}' for c in VIT_CONT] + \
                 ([c for c in C.columns if c.startswith('C_MH__')] if with_medhist else [])
        Bl = np.log(B[[f'B__{c}' for c in CSF_KEEP]])
        meta_f = f'{wdir}/cohort_meta.json'
        self.apoe_in = json.load(open(meta_f)).get('apoe_in', 'G') if os.path.exists(meta_f) else 'G'
        Cr = C[c_cols].reindex(co.index)
        if self.apoe_in == 'C':   # v2: APOE (số alen e4, e2) là cột của C; G chỉ có SNP-PC (set_snp)
            Cr = pd.concat([Cr, G.rename(columns=lambda c: c.replace('G__APOE_', 'C_APOE__')).reindex(co.index)], axis=1)
            G0 = pd.DataFrame(index=co.index)
        else:
            G0 = G.reindex(co.index).astype(float)
        self._G0 = G0
        self.raw = {'I': I.reindex(co.index), 'G': G0.copy(), 'C': Cr, 'B': Bl.reindex(co.index)}
        self.cat = {'I': set(), 'G': set(), 'B': set(),
                    'C': {f'C_DEM__{c}' for c in DEM_CAT} | {c for c in c_cols if c.startswith(('C_NEU__', 'C_MH__'))}}
        # thuốc: tập tên thuốc chuẩn hóa mỗi RID theo biến thể
        meds = pd.read_csv(f'{wdir}/features_C_meds_long.csv')
        # bỏ mã sentinel (-4, -1, 'nan', 'none'...) - không phải tên thuốc
        meds = meds[~meds.CMMED_norm.astype(str).str.fullmatch(r'-?\d+|nan|none|n/a|na|')]
        if meds_variant == 'noAD':
            # regex mở rộng: bắt lỗi chính tả (donepzil, doneprezil, nameda, galanthamine...); không bắt trazodone
            ad = meds.CMMED_norm.astype(str).str.contains(AD_MED_RE2, case=False, regex=True)
            meds = meds[~(meds.is_AD_med | ad | meds.is_cog_reason)]
        self.meds = None if meds_variant == 'none' else \
            meds.dropna(subset=['CMMED_norm']).groupby('RID').CMMED_norm.apply(set)

    def folds(self, splits_dir, seed):
        return json.load(open(f'{splits_dir}/p2_folds_seed{seed}.json'))['folds']

    def set_snp(self, snp_dir, seed, fold, splits_dir=None):
        """Thay khối SNP-PC của G bằng PC của (seed, fold) - PCA đã fit trên RID train của fold đó
        (make_snp_pcs.py). Gọi trước FoldPreprocessor.fit cho mỗi fold. splits_dir: kiểm PC sinh từ đúng split."""
        if splits_dir is not None:
            import hashlib
            want = json.load(open(f'{snp_dir}/meta.json'))['split_md5'][str(seed)]
            got = hashlib.md5(open(f'{splits_dir}/p2_folds_seed{seed}.json', 'rb').read()).hexdigest()
            assert want == got, 'SNP-PC được sinh từ split khác'
        pc = pd.read_csv(f'{snp_dir}/seed{seed}_fold{fold}.csv', index_col='RID')
        has = set(self.co.index[self.co.has_G_SNP])
        assert has <= set(pc.index), 'Thiếu PC cho RID có SNP'
        self.raw['G'] = pd.concat([self._G0, pc.reindex(self.co.index)], axis=1)
        self.snp_tag = (seed, fold)
        return self

    def add_block(self, mod, df, categorical=()):
        """Thêm/ghép đặc trưng vào một modality (vd. SNP PCs trên Colab). df index = RID, NaN khi không có."""
        self.raw[mod] = pd.concat([self.raw[mod], df.reindex(self.co.index)], axis=1)
        self.cat[mod] |= set(categorical)


class FoldPreprocessor:
    def __init__(self, data: P2Data, max_col_missing=MAX_COL_MISSING, topk_meds=50, require_all=True, scale='z'):
        # scale='z' (mặc định): chuẩn hóa z. scale='minmax': như pipeline Flex-MoE gốc - liên tục về [-1, 1] theo
        # min/max của TRAIN (test có thể vượt nhẹ, không clip), one-hot và multi-hot thuốc về {-1, 1}.
        assert scale in ('z', 'minmax')
        self.d, self.thr, self.topk, self.require_all, self.scale = data, max_col_missing, topk_meds, require_all, scale

    def fit(self, train_rids):
        d, tr_ids = self.d, pd.Index(train_rids)
        self.train_rids = set(tr_ids)
        self.params, self.dropped = {}, {}
        for m in MODS:
            df = d.raw[m]
            tr = df.loc[tr_ids][d.mask.loc[tr_ids, m] == 1]
            miss = tr.isna().mean()
            cols = [c for c in df.columns if miss[c] <= self.thr]
            self.dropped[m] = sorted(set(df.columns) - set(cols))
            cats = [c for c in cols if c in d.cat[m]]
            conts = [c for c in cols if c not in d.cat[m]]
            med = tr[conts].median()
            filled = tr[conts].fillna(med)
            if self.scale == 'z':
                mu, sd = filled.mean(), filled.std(ddof=0).replace(0, 1.0)
            else:   # x' = (x - lo) / (hi - lo) * 2 - 1 == (x - mu) / sd với mu = (lo+hi)/2, sd = (hi-lo)/2
                lo, hi = filled.min(), filled.max()
                mu, sd = (lo + hi) / 2, ((hi - lo) / 2).replace(0, 1.0)
            levels = {c: sorted(tr[c].dropna().unique().tolist()) for c in cats}
            names = conts + [f'{c}={v:g}' for c in cats for v in levels[c]]
            assert names or not self.require_all, f'Modality {m} không có đặc trưng nào (v2: G cần --snp-dir / set_snp)'
            self.params[m] = dict(conts=conts, cats=cats, med=med, mu=mu, sd=sd, levels=levels, names=names)
        if d.meds is not None:  # top-K thuốc theo tần suất trong train (RID có C)
            cnt = pd.Series([x for r in tr_ids if r in d.meds.index and d.mask.at[r, 'C'] for x in d.meds[r]])
            self.med_vocab = cnt.value_counts().head(self.topk).index.tolist()
            self.params['C']['names'] += [f'C_MED__{v}' for v in self.med_vocab]
        cv = d.co.loc[tr_ids, ['cov_AGE', 'cov_SEX', 'cov_EDUC']]
        self.cov_mu, self.cov_sd = cv.mean(), cv.std(ddof=0).replace(0, 1.0)
        check_banned([n for m in MODS for n in self.params[m]['names']])
        return self

    def _block(self, m, rids):
        p, df = self.params[m], self.d.raw[m].loc[rids]
        parts = [((df[p['conts']].fillna(p['med']) - p['mu']) / p['sd']).values]
        for c in p['cats']:
            oh = (np.stack([(df[c] == v).values for v in p['levels'][c]], 1).astype(float)
                  if p['levels'][c] else np.zeros((len(rids), 0)))
            parts.append(oh * 2 - 1 if self.scale == 'minmax' else oh)
        if m == 'C' and self.d.meds is not None:
            mh = np.zeros((len(rids), len(self.med_vocab)))
            col = {v: j for j, v in enumerate(self.med_vocab)}
            for i, r in enumerate(rids):
                for x in self.d.meds.get(r, ()):
                    if x in col:
                        mh[i, col[x]] = 1
            parts.append(mh * 2 - 1 if self.scale == 'minmax' else mh)
        X = np.concatenate(parts, 1)
        has = self.d.mask.loc[rids, m].values.astype(bool)
        X[~has] = 0.0                       # modality vắng: khối 0, thông tin nằm ở mask
        assert np.isfinite(X).all()
        return X.astype(np.float32)

    def transform(self, rids):
        rids = list(rids)
        X = {m: self._block(m, rids) for m in MODS}
        return X, self.d.mask.loc[rids, MODS].values

    def concat(self, rids, with_mask=True, nan_missing=False):
        """Nối các khối. nan_missing=True: modality vắng -> NaN (cho mô hình xử lý NaN gốc như HGB)."""
        X, M = self.transform(rids)
        parts, names = [], []
        for j, m in enumerate(MODS):
            b = X[m].astype(float)
            if nan_missing:
                b[M[:, j] == 0] = np.nan
            parts.append(b); names += self.params[m]['names']
        if with_mask:
            parts.append(M.astype(float)); names += [f'mask_{m}' for m in MODS]
        return np.concatenate(parts, 1), names

    def covariates(self, rids, phase=False):
        cv = (self.d.co.loc[list(rids), ['cov_AGE', 'cov_SEX', 'cov_EDUC']] - self.cov_mu) / self.cov_sd
        if phase:
            for p in PHASES:
                cv[f'ph_{p}'] = (self.d.co.loc[list(rids), 'phase'] == p).astype(float)
        return cv.values, list(cv.columns)

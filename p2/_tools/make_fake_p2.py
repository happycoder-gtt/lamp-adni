"""Tạo thư mục P2 GIẢ cùng cấu trúc với dữ liệu thật (cho p2data.P2Data) - chỉ để kiểm code. Không có dữ liệu ADNI."""
import hashlib, json, os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

root = sys.argv[1] if len(sys.argv) > 1 else 'p2/v2'
n_seeds, n_folds = 2, 5
rng = np.random.default_rng(0)
PATS = {(1, 1, 1, 1): 720, (1, 1, 1, 0): 340, (1, 0, 1, 0): 270, (1, 0, 1, 1): 62, (0, 0, 1, 0): 45,
        (0, 1, 1, 0): 18, (0, 1, 1, 1): 17, (0, 0, 0, 0): 4}
R = np.repeat(np.array(list(PATS)), list(PATS.values()), axis=0)
R = R[rng.permutation(len(R))]
n = len(R); rid = np.arange(1001, 1001 + n)
age = rng.normal(73, 7, n); sex = rng.integers(0, 2, n).astype(float); edu = rng.normal(16, 3, n)
late = (R[:, 3] == 0) & (R[:, 0] == 1)
sev = rng.normal(0, 1, n) + 0.03 * (age - 73) - 0.5 * late
y = np.digitize(sev, [-0.1, 1.1])
shared = rng.normal(0, 1, n)
pat = [''.join(m for m, r in zip('IGCB', row) if r) or 'none' for row in R]
co = pd.DataFrame({'RID': rid, 'y': y, 'pattern': pat, 'phase': np.where(late, 'ADNI3', 'ADNI2'),
                   'cov_AGE': age, 'cov_SEX': sex, 'cov_EDUC': edu,
                   **{f'has_{m}': R[:, j] for j, m in enumerate('IGCB')}, 'has_G_SNP': R[:, 1].astype(bool)})
w = f'{root}/w180'; os.makedirs(w, exist_ok=True)
co.to_csv(f'{w}/cohort.csv', index=False)
json.dump({'apoe_in': 'C'}, open(f'{w}/cohort_meta.json', 'w'))


def block(d, k, coef, has, extra=0.0):
    x = rng.normal(0, 1, (n, d)); x[:, :k] += coef * sev[:, None] + extra * shared[:, None]
    x[has == 0] = np.nan
    return x


I = pd.DataFrame(block(40, 8, 0.7, R[:, 0], 0.5), columns=[f'I__ST{j}' for j in range(40)]); I.insert(0, 'RID', rid)
I.to_csv(f'{w}/features_I.csv', index=False)
hasC = R[:, 2]
C = pd.DataFrame({'RID': rid})
for c in ['PTGENDER', 'PTHAND', 'PTMARRY', 'PTETHCAT', 'PTHOME', 'PTNOTRT']:
    C[f'C_DEM__{c}'] = np.where(hasC == 1, rng.integers(1, 3, n).astype(float), np.nan)
C['C_DEM__AGE'] = np.where(hasC == 1, age, np.nan); C['C_DEM__PTEDUCAT'] = np.where(hasC == 1, edu, np.nan)
for j in range(10):
    C[f'C_NEU__NX{j}'] = np.where(hasC == 1, (rng.random(n) < expit_ if (expit_ := 1 / (1 + np.exp(-(0.5 * sev - 1.5)))) is not None else 0).astype(float), np.nan)
for c in ['VSWEIGHT', 'VSHEIGHT', 'VSBPSYS', 'VSBPDIA', 'VSPULSE', 'VSRESP', 'VSTEMP']:
    C[f'C_VIT__{c}'] = np.where(hasC == 1, rng.normal(0, 1, n) + 0.15 * sev, np.nan)
C.to_csv(f'{w}/features_C.csv', index=False)
Bx = np.exp(block(3, 2, 0.9, R[:, 3], 0.5))
pd.DataFrame({'RID': rid, 'B__ABETA42': Bx[:, 0], 'B__TAU': Bx[:, 2], 'B__PTAU': Bx[:, 1]}).to_csv(f'{w}/features_B.csv', index=False)
pd.DataFrame({'RID': rid, 'G__APOE_e4': np.where(hasC == 1, rng.binomial(2, 0.2 + 0.1 * (y > 0)), np.nan),
              'G__APOE_e2': np.where(hasC == 1, rng.binomial(2, 0.08, n), np.nan)}).to_csv(f'{w}/features_G_apoe.csv', index=False)
pd.DataFrame({'RID': rid[:5], 'CMMED_norm': ['aspirin'] * 5, 'is_AD_med': False, 'is_cog_reason': False}).to_csv(
    f'{w}/features_C_meds_long.csv', index=False)

sp = f'{root}/splits'; sn = f'{root}/snp_pcs'; os.makedirs(sp, exist_ok=True); os.makedirs(sn, exist_ok=True)
md5 = {}
for s in range(n_seeds):
    folds = []
    strat = np.array([f'{a}_{b}' if PATS[tuple(r)] >= 60 else str(a) for a, b, r in zip(y, pat, R)])
    for f, (tv, te) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=s).split(rid, strat)):
        tr, va = train_test_split(tv, test_size=0.15, random_state=s, stratify=y[tv])
        folds.append(dict(fold=f, train=rid[tr].tolist(), val=rid[va].tolist(), test=rid[te].tolist()))
        pc = pd.DataFrame(rng.normal(0, 1, (n, 32)), columns=[f'G__PC{j}' for j in range(32)]); pc.insert(0, 'RID', rid)
        pc[R[:, 1] == 1].to_csv(f'{sn}/seed{s}_fold{f}.csv', index=False)
    json.dump({'folds': folds}, open(f'{sp}/p2_folds_seed{s}.json', 'w'))
    md5[str(s)] = hashlib.md5(open(f'{sp}/p2_folds_seed{s}.json', 'rb').read()).hexdigest()
json.dump({'split_md5': md5}, open(f'{sn}/meta.json', 'w'))
print('fake P2 at', root, 'n', n, 'labels', np.bincount(y).tolist())

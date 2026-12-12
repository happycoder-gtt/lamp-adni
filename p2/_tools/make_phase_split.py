#!/usr/bin/env python3
"""make_phase_split.py - Split kiểm định ngoài nội bộ theo phase (notes/12 §5).

Train/val: RID thuộc ADNI1, ADNIGO, ADNI2 (val = 15%, phân tầng nhãn x pattern như make_splits.py,
tầng < 10 RID gộp về nhãn; random_state = seed*100, giống fold 0 của make_splits).
Test: toàn bộ ADNI3 có >= 1 modality (pattern != 'none'). ADNI4 không dùng.
Đầu ra cùng định dạng make_splits.py, 1 fold (fold=0) / seed: <out>/p2_folds_seed{0,1,2}.json.
Chỉ in số đếm tổng hợp (ô < 10 in '<10').

Usage: python make_phase_split.py --cohort p2/v2/w180/cohort.csv --out p2/v2/splits_phase
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

SEEDS, VAL_FRAC, MIN_STRAT = (0, 1, 2), 0.15, 10
TRAIN_PH, TEST_PH, DROP_PH = ('ADNI1', 'ADNIGO', 'ADNI2'), ('ADNI3',), ('ADNI4',)


def strata(df, min_n=MIN_STRAT):
    s = df.label.astype(str) + '_' + df.pattern.astype(str)
    return s.where(s.map(s.value_counts()) >= min_n, df.label.astype(str) + '_rare').values


def make(co, seed):
    trv = co[co.phase.isin(TRAIN_PH)]
    te = co[co.phase.isin(TEST_PH) & (co.pattern.astype(str) != 'none')]
    rid = np.asarray(trv.index.values, dtype=np.int64)
    sss = StratifiedShuffleSplit(1, test_size=VAL_FRAC, random_state=seed * 100)
    itr, iva = next(sss.split(rid, strata(trv)))
    return [dict(fold=0, train=sorted(rid[itr].tolist()), val=sorted(rid[iva].tolist()),
                 test=sorted(te.index.astype(int).tolist()))]


def check(co, folds):
    fd = folds[0]
    tr, va, te = set(fd['train']), set(fd['val']), set(fd['test'])
    assert not (tr & te) and not (tr & va) and not (va & te), 'Giao RID giữa các tập'
    assert not (set(co.loc[list(tr | va), 'PTID']) & set(co.loc[list(te), 'PTID'])), 'Giao PTID'
    assert set(co.loc[list(tr | va), 'phase']) <= set(TRAIN_PH), 'train/val lẫn phase khác'
    assert set(co.loc[list(te), 'phase']) <= set(TEST_PH), 'test lẫn phase khác'
    assert tr | va == set(co.index[co.phase.isin(TRAIN_PH)]), 'thiếu RID train/val'
    for nm, s in (('train', tr), ('val', va), ('test', te)):
        assert co.loc[sorted(s)].label.nunique() == 3, f'{nm} thiếu nhãn'
    cnt = lambda v: int(v) if v >= 10 else '<10'
    rows = []
    for nm, s in (('train', tr), ('val', va), ('test', te)):
        sub = co.loc[sorted(s)]
        rows.append(dict(set=nm, n=len(s), **{f'lab_{k}': cnt(v) for k, v in sub.label.value_counts().items()},
                         **{f'pat_{k}': cnt(v) for k, v in sub.pattern.value_counts().items()}))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    co = pd.read_csv(a.cohort, index_col='RID')
    os.makedirs(a.out, exist_ok=True)
    print('ADNI4 bỏ:', int(co.phase.isin(DROP_PH).sum()), '| ADNI3 pattern none bỏ:',
          int((co.phase.isin(TEST_PH) & (co.pattern.astype(str) == 'none')).sum()))
    summ = []
    for seed in SEEDS:
        folds = make(co, seed)
        assert make(co, seed) == folds, 'Split không tất định'
        summ.append(check(co, folds).assign(seed=seed))
        json.dump(dict(seed=seed, k=1, val_frac=VAL_FRAC, min_strat=MIN_STRAT, design='phase: train ADNI1/GO/2, test ADNI3',
                       cohort=os.path.abspath(a.cohort), folds=folds),
                  open(f'{a.out}/p2_folds_seed{seed}.json', 'w'))
    summ = pd.concat(summ)
    summ.to_csv(f'{a.out}/split_summary.csv', index=False)
    print(summ.fillna('').to_string(index=False))
    print('OK: mọi kiểm tra leakage đạt; test giống nhau giữa các seed:',
          len({tuple(json.load(open(f'{a.out}/p2_folds_seed{s}.json'))['folds'][0]['test']) for s in SEEDS}) == 1)


if __name__ == '__main__':
    main()

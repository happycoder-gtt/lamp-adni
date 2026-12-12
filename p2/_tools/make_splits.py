#!/usr/bin/env python3
"""make_splits.py - Split P2: 5-fold x seed {0,1,2} theo RID (notes/06 §4.3).

Phân tầng nhãn x pattern (pattern của cohort chính ±180); tầng có < MIN_STRAT RID gộp về nhãn.
Validation = 15% của fold train, phân tầng cùng cách (StratifiedShuffleSplit, cùng seed).
Một split dùng chung cho mọi biến thể cửa sổ/đặc trưng (cùng tập RID) để so sánh ghép cặp.

Usage: python make_splits.py --cohort p2/w180/cohort.csv --out p2/splits
"""
import argparse, json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

SEEDS, K, VAL_FRAC, MIN_STRAT, MIN_REPORT = (0, 1, 2), 5, 0.15, 10, 30


def strata(df, min_n=MIN_STRAT):
    s = df.label.astype(str) + '_' + df.pattern.astype(str)
    return s.where(s.map(s.value_counts()) >= min_n, df.label.astype(str) + '_rare').values


def make(co, seed):
    rid = np.asarray(co.index.values, dtype=np.int64)
    st = strata(co)
    folds = []
    for f, (tr, te) in enumerate(StratifiedKFold(K, shuffle=True, random_state=seed).split(rid, st)):
        st_tr = strata(co.iloc[tr])
        sss = StratifiedShuffleSplit(1, test_size=VAL_FRAC, random_state=seed * 100 + f)
        itr, iva = next(sss.split(tr, st_tr))
        folds.append(dict(fold=f, train=sorted(rid[tr[itr]].tolist()), val=sorted(rid[tr[iva]].tolist()),
                          test=sorted(rid[te].tolist())))
    return folds


def check(co, folds):
    """Kiểm tra chống leakage; trả về bảng tóm tắt từng fold. Assert khi vi phạm."""
    all_rid, seen_test, rows = set(co.index), [], []
    main_pat = co.pattern.value_counts()
    main_pat = set(main_pat[main_pat >= MIN_REPORT].index)
    for fd in folds:
        tr, va, te = set(fd['train']), set(fd['val']), set(fd['test'])
        assert not (tr & te) and not (tr & va) and not (va & te), 'Giao RID giữa các tập'
        assert tr | va | te == all_rid, 'Thiếu/thừa RID'
        assert len(fd['train']) == len(tr), 'RID lặp trong train'
        # PTID cũng phải tách (RID<->PTID 1-1 nhưng kiểm lại)
        assert not (set(co.loc[list(tr | va), 'PTID']) & set(co.loc[list(te), 'PTID'])), 'Giao PTID'
        sub = co.loc[sorted(te)]
        assert sub.label.nunique() == 3, 'Fold test thiếu nhãn'
        miss = main_pat - set(sub.pattern)
        assert not miss, f'Fold test thiếu pattern chính {miss}'
        assert co.loc[sorted(va)].label.nunique() == 3, 'Val thiếu nhãn'
        seen_test += fd['test']
        rows.append(dict(fold=fd['fold'], n_train=len(tr), n_val=len(va), n_test=len(te),
                         **{f'test_{k}': int(v) for k, v in sub.label.value_counts().items()},
                         **{f'test_phase_{k}': int(v) for k, v in sub.phase.value_counts().items()}))
    assert sorted(seen_test) == sorted(all_rid), 'Mỗi RID phải nằm trong test đúng 1 lần'
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    co = pd.read_csv(a.cohort, index_col='RID')
    os.makedirs(a.out, exist_ok=True)
    summ = []
    for seed in SEEDS:
        folds = make(co, seed)
        s = check(co, folds).assign(seed=seed)
        # tái lập: chạy lại phải ra y hệt
        assert make(co, seed) == folds, 'Split không tất định'
        json.dump(dict(seed=seed, k=K, val_frac=VAL_FRAC, min_strat=MIN_STRAT,
                       cohort=os.path.abspath(a.cohort), folds=folds),
                  open(f'{a.out}/p2_folds_seed{seed}.json', 'w'))
        summ.append(s)
    summ = pd.concat(summ)
    summ.to_csv(f'{a.out}/split_summary.csv', index=False)
    print(summ.to_string(index=False))
    print('OK: mọi kiểm tra leakage đạt')


if __name__ == '__main__':
    main()

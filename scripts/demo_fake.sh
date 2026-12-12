#!/usr/bin/env bash
# End-to-end smoke test on SYNTHETIC data with the same file layout as the ADNI pipeline (no ADNI access needed).
# Run from the repository root:  bash scripts/demo_fake.sh      (~10 min on 2 CPU cores; 2 seeds x 2 folds)
set -euo pipefail
T=p2/_tools
S="--seeds 0 1 --folds 0 1"
python $T/test_poolcore.py                                    # unit checks of the pool
python $T/make_fake_p2.py p2/v2                               # fake cohort, splits (2 seeds x 5 folds), SNP PCs; demo uses folds 0-1
python $T/run_baselines.py --meds none --snp-dir p2/v2/snp_pcs --models demo_lr hgb $S
python $T/hgb_nocw.py $S
python $T/p3_tab.py --models hgb $S
python $T/pool_hgb.py $S --jobs 2                             # first-order pool + prior-correction variants
python $T/pool_lattice.py $S --jobs 2                         # two-level lattice, first-order pool, joint GBDT
python $T/pool_dose.py $S --levels full --jobs 2              # late fusion (and rare-pattern experiment, level 'full')
python $T/pool_lattice_full.py $S --p3                        # LAMP (full lattice) + simulated masking
python $T/lattice_full_eval.py --part cv $S --n-boot 200
python $T/lattice_full_eval.py --part p3 $S --n-boot 200
echo "DEMO OK"

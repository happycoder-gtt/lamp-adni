#!/usr/bin/env bash
# Full pipeline on ADNI. Run from the repository root after placing the ADNI files under ./adni (see README).
# Steps 1-2 need PLINK 1.9 + pandas-plink + anndata (run them in a separate environment if pandas-plink
# downgrades numpy). Step 5c needs PyTorch. Everything else: scikit-learn only, CPU.
set -euo pipefail
T=p2/_tools
APOERES=$(ls adni/biospecimen/APOERES_Tables_*/All_Subjects_APOERES_*.csv)

# 1. Genetics: 5 PLINK packages -> QC'd SNP matrix (34,051 SNPs in our download)
python genomics/build_genomic.py --raw adni/genomic --work /tmp/gwork --plink plink \
       --out genomic/genomic_merged_fix.h5ad --apoeres "$APOERES"
# 2. Cohort (one row per participant at baseline, +/-180 days) and splits
python $T/cohort.py --data . --out p2/v2/w180
python $T/make_splits.py --cohort p2/v2/w180/cohort.csv --out p2/v2/splits
python $T/make_phase_split.py --cohort p2/v2/w180/cohort.csv --out p2/v2/splits_phase
# 3. SNP principal components, PCA fitted on each training fold
python $T/make_snp_pcs.py --wdir p2/v2/w180 --splits p2/v2/splits       --h5ad genomic/genomic_merged_fix.h5ad --out p2/v2/snp_pcs
python $T/make_snp_pcs.py --wdir p2/v2/w180 --splits p2/v2/splits_phase --h5ad genomic/genomic_merged_fix.h5ad --out p2/v2/snp_pcs_phase
# 4. Baselines (natural missingness)
python $T/run_baselines.py --meds none --snp-dir p2/v2/snp_pcs --models demo_lr hgb
python $T/hgb_nocw.py
python $T/run_mlp.py --meds none --snp-dir p2/v2/snp_pcs --models mlp_mask          # 5c: PyTorch
python $T/p3_tab.py --models hgb                                                       # GBDT under masking
# 5. Pools
python $T/pool_hgb.py --jobs 2
python $T/pool_lattice.py --jobs 2
python $T/pool_dose.py --jobs 2
python $T/pool_lattice_full.py --p3
python $T/pool_robust.py --jobs 2
# 6. Phase shift
python $T/pool_lattice.py      --splits p2/v2/splits_phase --snp-dir p2/v2/snp_pcs_phase --folds 0 --out p2/v2/pool/lattice_phase
python $T/pool_lattice_full.py --splits p2/v2/splits_phase --snp-dir p2/v2/snp_pcs_phase --folds 0 --seeds 0 1 2 \
       --out p2/v2/pool/lattice_full_phase
# 7. Tables
python $T/lattice_full_eval.py --part cv          # Table II
python $T/lattice_full_eval.py --part p3          # Table III
python $T/lattice_full_eval.py --part phase       # phase shift + Table IV
python $T/pool_dose_eval.py --part identity       # label-free identity (Corollary)
python $T/pool_eval.py                            # unlabeled prior re-estimation (Table V)
python $T/pool_robust_eval.py                     # minimax prior (Table V)
python $T/pool_dose_eval.py --part dose           # rare-pattern experiment (Table V)

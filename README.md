# LAMP: lattice pooling of modality-subset experts for Alzheimer's disease diagnosis with missing modalities

Code for the paper *LAMP: Lattice Pooling of Modality-Subset Experts for Alzheimer's Disease Diagnosis with Missing Modalities* (submitted to FJCAI 2027).

LAMP trains one probabilistic expert for every non-empty subset of modalities and combines the experts that are available for a patient by a log-linear pool around a demographic prior. The pool weights are learned by one convex fit. An absent modality simply removes every expert that uses it, so no imputation or missing-modality embedding is needed.

```
log q(y | x_O, z, r) = log π(y | z, r) + Σ_{∅≠S⊆O} θ_S [log p_S(y | x_S, z) − log π_S(y | z)] − log Z
```

## Data: ADNI cannot be redistributed

**This repository contains no ADNI data, no derived features and no model weights.** The ADNI Data Use Agreement does not allow participant-level data, or anything derived from it at the participant level, to be shared. To reproduce the results you need your own ADNI access:

1. Apply for access at <https://adni.loni.usc.edu> (Data Use Agreement + online application; approval usually takes a few days to weeks).
2. In the Image and Data Archive (IDA), download the tables and genetic packages listed below.
3. Place them under `./adni/` with the layout below. `cohort.py` finds files by pattern, so the date suffix in the file names may differ.

Without ADNI access you can still run the whole pipeline on synthetic data with the same file layout: `bash scripts/demo_fake.sh`.

### Files to download from ADNI (IDA → Download → Study Data / Genetic Data)

| Folder under `adni/` | File (pattern) | ADNI table | Used for |
| --- | --- | --- | --- |
| `labels/` | `DXSUM_*.csv` | Diagnostic Summary | baseline diagnosis (label), baseline date |
| `labels/` | `REGISTRY_*.csv` | Registry | fallback baseline date |
| `labels/` | `ROSTER_*.csv` | Roster | PTID ↔ RID mapping for genetics |
| `image/` | `UCSFFSX7_*.csv` | UCSF FreeSurfer 7 cross-sectional | imaging block (ROI measures) |
| `clinical/PTDEMOG_Tables_*/` | `All_Subjects_PTDEMOG_*.csv`, `DATADIC_*.csv` | Demographics | clinical block, covariates |
| `clinical/NEUROEXM_Tables_*/` | `All_Subjects_NEUROEXM_*.csv`, `DATADIC_*.csv` | Neurological exam | clinical block |
| `clinical/VITALS_Tables_*/` | `All_Subjects_VITALS_*.csv`, `DATADIC_*.csv` | Vital signs | clinical block |
| `clinical/RECCMEDS_Tables_*/` | `All_Subjects_RECCMEDS_*.csv` | Concomitant medications | not used in the main analysis (`--meds none`) but read by `cohort.py` |
| `biospecimen/UPENNBIOMK_ROCHE_ELECSYS_Tables_*/` | `All_Subjects_*.csv` | UPenn CSF Elecsys | CSF block (Aβ42, t-tau, p-tau) |
| `biospecimen/APOERES_Tables_*/` | `All_Subjects_APOERES_*.csv` | APOE genotypes | APOE ε4/ε2 counts (clinical block) |
| `genomic/ADNI_1_GWAS_Plink/` | `ADNI_cluster_01_forward_757LONI.{bed,bim,fam}` | ADNI1 GWAS | genetic block |
| `genomic/ADNI_GO2_sets1-9/` | `ADNI_GO_2_Forward_Bin.{bed,bim,fam}` | ADNI GO/2 GWAS, sets 1–9 | genetic block |
| `genomic/ADNI_GO2_sets10-15/` | `ADNI_GO2_GWAS_2nd_orig_BIN.{bed,bim,fam}` | ADNI GO/2 GWAS, sets 10–15 | genetic block |
| `genomic/ADNI3_set1/` | `ADNI3_PLINK_Final.{bed,bim,fam}` | ADNI3 GWAS, set 1 | genetic block |
| `genomic/PLINKFinal_ADNI_20231107/PLINK_Final/` | `ADNI3_PLINK_FINAL_2nd.{bed,bim,fam}` | ADNI3 GWAS, set 2 | genetic block |

Our downloads were made on 2–19 November 2026. ADNI tables are updated over time, so a newer download may give slightly different counts (we obtained 2,958 baseline participants, 2,950 with at least one modality). `cohort.py` writes the MD5 of every input file and the counts to `p2/v2/w180/cohort_meta.json`, so you can check your download against ours (Table I of the paper). The genetic packages total a few GB; everything else is small.

Diagnostic cognitive scores (MMSE, CDR, ADAS, MoCA, logical memory) are **never** used as inputs; `cohort.py` asserts this.

### Expected layout

```
lamp-adni/
├── adni/                  # your ADNI download (git-ignored)
├── genomic/               # built by genomics/build_genomic.py (git-ignored)
├── genomics/build_genomic.py
├── p2/
│   ├── _tools/            # all analysis code
│   └── v2/                # cohort, splits, SNP PCs, predictions, tables (git-ignored, generated)
├── synth/sim.py           # synthetic checks of the propositions
└── scripts/               # run_adni.sh, demo_fake.sh
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # numpy, pandas, scipy, scikit-learn 1.7.2, threadpoolctl
# optional: genetics (step 1) – PLINK 1.9 binary on PATH, plus
pip install pandas-plink anndata           # in a separate environment if it downgrades numpy
# optional: MLP baseline
pip install torch
```

All models except the MLP baseline run on CPU. LAMP takes about 50 s per fold on 4 cores.

## Reproducing the paper

`bash scripts/run_adni.sh` runs every step in order. The main steps:

| Step | Script | Output |
| --- | --- | --- |
| Genetics QC (34,051 SNPs) | `genomics/build_genomic.py` | `genomic/genomic_merged_fix.h5ad` |
| Cohort and features | `p2/_tools/cohort.py` | `p2/v2/w180/` |
| Splits (5-fold × 3 seeds; phase split) | `make_splits.py`, `make_phase_split.py` | `p2/v2/splits*/` |
| SNP PCs per training fold | `make_snp_pcs.py` | `p2/v2/snp_pcs*/` |
| Baselines | `run_baselines.py`, `hgb_nocw.py`, `run_mlp.py`, `p3_tab.py` | `p2/v2/runs/`, `p2/v2/pool/baselines/`, `p2/v2/p3/` |
| First-order pool, two-level lattice | `pool_hgb.py`, `pool_lattice.py` | `p2/v2/pool/runs/`, `p2/v2/pool/lattice/` |
| **LAMP** (full lattice) + masking | `pool_lattice_full.py --p3` | `p2/v2/pool/lattice_full/` |
| Phase shift | `pool_lattice*.py --splits p2/v2/splits_phase …` | `p2/v2/pool/lattice*_phase/` |
| Table II, III, IV | `lattice_full_eval.py --part cv / p3 / phase` | printed + CSV |
| Label-free identity (Corollary) | `pool_dose_eval.py --part identity` | printed + CSV |
| Negative results (Table V) | `pool_eval.py`, `pool_robust_eval.py`, `pool_dose_eval.py --part dose` | printed + CSV |
| Added baselines and ablations (modality-dropout GBDT, reduced-feature models, pattern submodels, prior without the mask, lambda sensitivity, divergence bound under shift) | `review_runs.py --p3` (needs the cache of `pool_lattice_full.py`), then `review_eval.py --part cv|weights|identity|p3|phase` | `p2/v2/pool/review/` |
| Latent Gaussian PoE baseline (our implementation, numpy + autograd) | `gpoe_np.py --tune`, then `gpoe_np.py --seeds 0 1 2 --p3`; evaluated by `review_eval.py --cmp "latent Gaussian PoE"` | `p2/v2/pool/gpoe/` |
| Second-round analyses: unconstrained stacking, hippocampus-dependent masking, cross-fitted temperature scaling of every model, oracle prior adjustment on ADNI3 | `review2_runs.py --p3h`, then `review2_eval.py --part ts|stack|p3h|oracle` | `p2/v2/pool/review2/` |

Every script can be resumed after an interruption: finished (seed, fold) tasks are skipped. All evaluation scripts print aggregate numbers only.

The core method is in `p2/_tools/poolcore.py` (`fit_pool`, `fit_lattice`, `predict_logp`, `predict_lattice`) and the full lattice in `p2/_tools/pool_lattice_full.py`. `synth/sim.py` reproduces the synthetic checks of the propositions (`python synth/sim.py <1..5> <n_seeds>`).

## Pre-registration

Predictions and decision rules were written down, with dates, before each experiment was run, and exploratory analyses are labelled as such in the paper. The dated notes (in Vietnamese, with English summaries) will be released in `prereg/` together with the camera-ready version of the paper.

## Notes on the code

- Comments and docstrings are partly in Vietnamese and refer to the authors' internal lab notes (`notes/NN`); the logic is self-contained in the code.
- `unco_c3.py` is needed by `run_mlp.py` for an auxiliary MLP variant not used in this paper.

## Citation

The paper is under double-blind review at FJCAI 2027. Until it is published, please cite this repository:

```bibtex
@misc{lamp_adni_2026,
  title  = {{LAMP}: Lattice pooling of modality-subset experts for {A}lzheimer's disease diagnosis with missing modalities},
  author = {{The LAMP-ADNI authors}},
  year   = {2026},
  note   = {Code repository}
}
```

## Acknowledgment

Data used in the preparation of this work were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu). As such, the investigators within the ADNI contributed to the design and implementation of ADNI and/or provided data but did not participate in the analysis or writing of this work. A complete listing of ADNI investigators can be found at: http://adni.loni.usc.edu/wp-content/uploads/how_to_apply/ADNI_Acknowledgement_List.pdf

Data collection and sharing for the Alzheimer's Disease Neuroimaging Initiative (ADNI) is funded by the National Institute on Aging (National Institutes of Health Grant U19AG024904). The grantee organization is the Northern California Institute for Research and Education. In the past, ADNI has also received funding from the National Institute of Biomedical Imaging and Bioengineering, the Canadian Institutes of Health Research, and private sector contributions through the Foundation for the National Institutes of Health (FNIH) including generous contributions from the following: AbbVie, Alzheimer's Association; Alzheimer's Drug Discovery Foundation; Araclon Biotech; BioClinica, Inc.; Biogen; Bristol-Myers Squibb Company; CereSpir, Inc.; Cogstate; Eisai Inc.; Elan Pharmaceuticals, Inc.; Eli Lilly and Company; EuroImmun; F. Hoffmann-La Roche Ltd and its affiliated company Genentech, Inc.; Fujirebio; GE Healthcare; IXICO Ltd.; Janssen Alzheimer Immunotherapy Research & Development, LLC.; Johnson & Johnson Pharmaceutical Research & Development LLC.; Lumosity; Lundbeck; Merck & Co., Inc.; Meso Scale Diagnostics, LLC.; NeuroRx Research; Neurotrack Technologies; Novartis Pharmaceuticals Corporation; Pfizer Inc.; Piramal Imaging; Servier; Takeda Pharmaceutical Company; and Transition Therapeutics.

## License

MIT (see `LICENSE`). The license covers the code only; ADNI data remain subject to the ADNI Data Use Agreement.

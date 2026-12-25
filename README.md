# nhanes-male-osteoporosis-screening

Analysis code and derived results for the manuscript:

**Development and temporal external validation of a simple screening model for prevalent osteoporosis in men aged 50 years and older: a cross-sectional analysis of NHANES 2005–2018**

Authors: Yincang Wang, Fubiao Yang, Xiaodong Li, Dongyu Shang, Yuhe Gao, Bo Liu, Xilin Xu, Shujun Ren

---

## What this repository contains

| Folder | Content |
|---|---|
| `code/` | Python pipeline: download → merge → cohort → model/validation → tables → figures → revision analyses |
| `data/processed/` | Processed analysis cohorts derived from public NHANES data (no restricted data) |
| `results/tables/` | Table 1–4, Table 3b, Table S3, Table S4, model equation |
| `results/figures/` | Fig. 1–5, Fig. S1, Fig. S4 (PNG, 600 dpi) |
| `results/logs/` | `performance.json`, `revision_results.json`, `flow_counts.json`, `missingness.csv` |
| `results/models/` | Individual predicted risks for derivation and validation cohorts |

## Data

Public data from the U.S. National Health and Nutrition Examination Survey (NHANES), downloaded from the CDC National Center for Health Statistics: https://www.cdc.gov/nchs/nhanes/

- Development: NHANES 2005–2006, 2007–2008, 2009–2010
- Temporal validation: NHANES 2013–2014, 2017–2018
- Population: men aged ≥50 years with valid femoral neck bone mineral density (DXA)
- Outcome: osteoporosis, femoral neck T-score ≤ −2.5 (young-adult male reference, 2005–2010 men aged 20–29: mean 0.973 g/cm², SD 0.144)

Raw XPT files are not redistributed here; `code/01_download.py` retrieves them directly from CDC and `code/02_clean_merge.py` rebuilds `data/processed/merged_raw.csv`. The two analysis cohorts (`cohort_completecase.csv`, `cohort_all_with_bmd.csv`) and all result files are included so that analyses can be inspected and re-run offline (scripts 03–07).

## Model

Six predictors: age, weight, race/ethnicity (non-Hispanic White vs other), alkaline phosphatase (ALP), estimated glomerular filtration rate (eGFR), and neutrophil-to-lymphocyte ratio (NLR).

Linear predictor = −1.109 + 0.0415 × age (years) − 0.0623 × weight (kg) + 0.888 × (non-Hispanic White) + 0.00601 × ALP (U/L) − 0.00979 × eGFR (mL/min/1.73 m²) + 0.0694 × NLR.

## Key results

| Analysis | n | Events | AUC (95% CI) |
|---|---|---|---|
| Derivation (2005–2010) | 2,578 | 159 | 0.805 (0.768–0.841); optimism-corrected 0.800 |
| Temporal validation (2013–2018) | 1,731 | 126 | 0.828 (0.789–0.861) |
| OST (validation) | 1,731 | 126 | 0.795 (DeLong P=0.0002) |

- Calibration (validation): slope 1.13 (0.95–1.34), calibration-in-the-large 0.37 (0.17–0.54), Brier score 0.059
- Reclassification vs OST: NRI 0.583 (0.417–0.752), IDI 0.020 (0.010–0.031)
- Leave-one-cycle-out cross-validation: AUC 0.767–0.831
- Sensitivity: multiple imputation 0.803; WHO female reference (BMD ≤0.56 g/cm²) 0.803; four-variable model (without eGFR/NLR) 0.828; 15-variable model 0.827

## Requirements

Python 3.10+ (tested on 3.13). Install dependencies:

```bash
pip install -r requirements.txt
```

## Reproducing the analyses

```bash
cd code
python 99_run_all.py
```

`99_run_all.py` runs the full pipeline in order. `01_download.py` downloads ~85 XPT files from CDC (needs internet); if you only want to re-run the analysis from the included processed data, run:

```bash
cd code
python 03_cohort_baseline.py
python 04_model_validation.py
python 05_tables.py
python 06_flow_figure.py
python 07_revision_analyses.py
```

| Script | Purpose |
|---|---|
| `01_download.py` | Download NHANES XPT files (5 cycles) to `data/raw/` |
| `02_clean_merge.py` | Clean and merge cycles; derive variables → `data/processed/merged_raw.csv` |
| `03_cohort_baseline.py` | Build cohorts, T-scores, osteoporosis outcome, Table 1, flow counts |
| `04_model_validation.py` | Logistic model, temporal validation, calibration, DCA, DeLong, NRI/IDI, bootstrap optimism, IECV |
| `05_tables.py` | Table 3 and additional metrics |
| `06_flow_figure.py` | Figure S1 flow diagram |
| `07_revision_analyses.py` | Multiple imputation, WHO reference definition, subgroups, restricted cubic splines, four-variable model, DCA vs OST |

All scripts use paths relative to the repository root; random seeds are fixed (2026–2028).

## License

MIT — see `LICENSE`.

## Citation

If you use this code, please cite the manuscript above. The code is archived on Zenodo:

- Concept DOI (all versions): [10.5281/zenodo.25621087](https://doi.org/10.5281/zenodo.25621087)
- Version DOI (v1.0.1): [10.5281/zenodo.25621088](https://doi.org/10.5281/zenodo.25621088)

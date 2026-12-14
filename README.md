# Confounding in smartwatch-based Parkinson's disease classification (PADS)

Code for the paper:

> R. Nusrat, M. A. Haque. *Device, protocol and demographic confounding in smartwatch-based Parkinson's disease classification: a confound-controlled re-analysis of the PADS dataset.* Submitted to Computers in Biology and Medicine.

The code re-analyses the public PADS dataset (469 participants, smartwatch on each wrist, 11 tasks) with evaluation designs that control sex, age and watch model, and checks four tremor markers in the independent PD-BioStampRC21 cohort.

## Data (not included)

Download the datasets from their original sources and cite them:

- **PADS v1.0.0**, PhysioNet: https://doi.org/10.13026/m0w9-zx22
  Varghese J. et al. *npj Parkinson's Disease* 10, 9 (2024). https://doi.org/10.1038/s41531-023-00625-7
- **PD-BioStampRC21**, IEEE DataPort: https://doi.org/10.21227/g2g8-1503
  Adams J.L. et al. *npj Parkinson's Disease* 7, 106 (2021). https://doi.org/10.1038/s41531-021-00248-w

Set the PADS folder once (default `D:\pads`):

```
set PADS_ROOT=D:\pads          (Windows)
export PADS_ROOT=/path/to/pads (Linux / macOS)
```

## Install

```
conda create -n pads python=3.11
conda activate pads
pip install -r requirements.txt
```

## Run

Windows: `run_all.bat` runs every step in order and writes logs to `logs/`.
Otherwise, run the steps in this order:

| Step | Script | Output |
|---|---|---|
| Signals and features | `step2_features.py`, `step2b_clinical_features.py`, `step3_labels.py` | `data/*.csv` |
| Fold artefact | `a0_cv_artifact.py` | Fig. 2C |
| Main evaluation (7 designs) | `a1_main_eval.py "PD vs DD"`, `a1_main_eval.py "PD vs HC"` | Fig. 3, Table S1–S2 |
| Device and protocol | `a2_device.py`, `a2b_device_controls.py`, `a2c_protocol_probe.py` | Fig. 4, Table S3–S4 |
| Differential diagnosis | `a3_differential.py` | Fig. 5, Table S7 |
| What carries the signal | `a4_importance.py pd_vs_dd / pd_vs_hc / subtype`, `a4b_protocol_families.py` | Fig. 6, Table S8 |
| Classifiers, learning curves | `a5_models_learning.py models / learning` | Fig. S1, Fig. 7C |
| Permutation tests | `a6_permutation.py "PD vs DD" signal 200` (etc.) | Fig. S2 |
| Robustness | `a9_robustness.py tuning / caliper` | Table S6 |
| Subgroups | `a10_subgroups.py` | Table S5, Fig. S5 |
| Simulation | `a11_simulation.py` | Fig. S4 |
| Multiplicity | `a12_multiplicity.py` | Holm correction |
| Learned baselines | `step7a_build_array.py`, `a7_deep_cnn.py`, `a8_minirocket.py` | Table S6 |
| External check | `b2_biostamp_tasks.py <BioStamp zip>`, `b3_external_validation.py` | Table S9, Fig. S7 |
| Figures and tables | `make_figures.py` | `figures/`, `tables/` |

`common.py` holds the shared evaluation code (designs, design-preserving folds, model, calibration, bootstrap, permutation).
`authors_subset_patched.py` is the PADS authors' subset script with a one-line fix for pandas >= 2.2; it rebuilds `data/authors_gender_matched_ids.csv`.

The `results/`, `figures/` and `tables/` folders contain the outputs reported in the paper. The full pipeline was run on Linux and Windows; all AUCs agreed within 0.005.

## Licence

Code: MIT (see `LICENSE`). The datasets keep their own licences.

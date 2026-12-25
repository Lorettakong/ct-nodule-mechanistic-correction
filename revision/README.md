# Revision analyses (BSPC major revision)

This folder contains the code and aggregate outputs for the revised manuscript
*Gompertz-Based Residual Correction and Uncertainty Calibration for Sparse
Longitudinal CT-Derived Lung Nodule Volume Forecasting* (Kong and Ma), submitted
to *Biomedical Signal Processing and Control*. The files in the repository root
correspond to the original submission and are kept unchanged.

## Data policy

Only analysis code and aggregate results are distributed here. Per-patient and
per-trajectory prediction files, locked partition memberships, sealed outcomes,
and files linking NLST participants to tumor annotations are **not** included.
They can be regenerated from the public sources listed in the manuscript
(NLSTt via STMixer, NLSTx, NLSTSeg, and NLST CT on TCIA) using the scripts
below, subject to the corresponding data-use terms. Exceptions are the HMC
convergence diagnostics in `01_core_hmc_and_residual/`, which are keyed by public
NLSTt trajectory identifiers and are referenced in the manuscript.

Scripts locate the repository root relative to their own location. Set
`BSPC_REPO` (repository root), `BSPC_SHARED` (folder containing the repository
and public NLSTx/NLSTSeg downloads) or `BSPC_TUMOR_CSV` to override the defaults.
Some scripts also expect intermediate outputs (for example the multichain HMC
forecasts) produced by earlier steps; run the folders in numerical order.

## Map from manuscript items to folders

| Manuscript item | Folder | Main outputs |
|---|---|---|
| Bayesian Gompertz reference: four-chain HMC, diagnostics (Section 5.6, Supplementary Section S12 and Table S14), quadrature cross-check | `01_core_hmc_and_residual/` | `run_multichain_gompertz.py`, `summarize_chain_ess.py`, `check_gompertz_quadrature.py`, `supplement_hmc_per_trajectory_ess.csv` |
| Residual regressor, GP comparator and direct CT regression (Section 4.2); model-family selection (Supplementary Table S1) | `01_core_hmc_and_residual/` | `nlstt_population_residual_pipeline.py`, `compare_grouped_gp.py`, `compare_direct_and_residual.py` |
| Matched primary-cohort benchmark, Table 2 (persistence, damped log-linear, population-informed Gompertz, direct CT regression, GP, Gompertz + residual) | `02_primary_cohort_benchmarks/` | `run.py`, `metrics.csv`, `paired_patient_bootstrap.csv` |
| Paired differences, challenging cases (Table 5), growth-stratum differences (Table 4), feature ablation (Table 3), noise and prior sensitivity (Supplementary Table S5), normalized interval widths | `03_primary_cohort_statistics/` | `recompute.py`, `paired_*.csv`, `challenge.csv`, `remaining.csv`, `noise_prior_sensitivity/`, `normalized_interval_widths.csv` |
| Growth-event evaluation (Supplementary Table S10), stratum diagnostics (Supplementary Tables S7–S8), fold-level calibration (Supplementary Table S4), feature ablation before and after calibration (Supplementary Table S6), patient-level calibration (Supplementary Section S4) | `04_growth_strata_events_calibration/` | `analyze.py`, `events.csv`, `strata.csv`, `folds.csv`, `features.csv`, `patient_max.csv` |
| Persistence-reference ablation (Supplementary Section S3) | `05_persistence_reference_ablation/` | `run_persistence_residual.py`, `metrics.csv`, `paired.csv` |
| Same-source patient-disjoint confirmation cohort (501 test trajectories; Table 6), cohort composition (Supplementary Table S12) | `06_confirmation_cohort/` | `protocol.txt`, `prepare.py`, `predict.py`, `score.py`, `unified_test_metrics.csv` |
| Direct CT regression and persistence on the confirmation cohort | `06_confirmation_cohort/direct_regression_and_persistence/` | `run.py`, `comparison.csv`, `paired.csv` |
| Five additional patient-disjoint draws | `06_confirmation_cohort/additional_patient_draws/` | `run.py`, `aggregate/` |
| Signed and equal-tailed calibration sensitivity (Supplementary Section S4) | `06_confirmation_cohort/alternative_calibration_rules/` | `run.py`, `equal_tailed.py` |
| 8,603-trajectory MAP robustness analysis (Supplementary Table S9) | `07_map_8603_robustness/` | `run_nlstt_8603_map_robustness.py`, summary CSVs |
| NLSTx diameter analysis by malignancy status (Section 6.8, Supplementary Table S13), paired bootstrap, directional errors | `08_nlstx_malignancy/` | `compare.py`, `subgroups.py`, `revise.py`, `metrics.csv`, `subgroup_metrics.csv`, `directional_errors.csv` |
| NLSTSeg lesion-linkage feasibility audit | `09_nlstseg_linkage_audit/` | `audit_nlstseg_candidates.py` (code only) |
| Retrospective nested feature-set selection sensitivity (Section 6.3, Supplementary Section S13 and Table S15) | `11_nested_feature_selection/` | `run_nested_feature_selection.py`, `reproduce_hmc.py`, `README_nested.txt`, `results/summary.csv`, `results/nested_folds.csv` |
| Volume point forecast sensitivity (Supplementary Section S5) | `12_point_forecast_sensitivity/` | `volume_check.py`, `volume_choice.csv` |
| Figures 4–8 and Supplementary Fig. S1 | `13_figures/` | `make_figures.py` |
| Supplementary Material (Supplementary Sections S1–S13, Tables S1–S15, Fig. S1) | `supplementary/` | `supplementary.pdf`, `supplementary.tex`, `bspc_revision_case_examples.png` |

## Exploratory analyses not reported in the manuscript

`10_exploratory_not_reported/adaptive_intervals/` contains an exploratory
comparison of adaptive (width-scaled) conformal intervals that was run during
revision but is not reported in the manuscript. It is included for
transparency.

## Requirements

Python 3.10 or later with NumPy, SciPy, and pandas. See `../requirements.txt`.

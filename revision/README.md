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
| Bayesian Gompertz reference: four-chain HMC, diagnostics (Section 5.6), quadrature cross-check | `01_core_hmc_and_residual/` | `run_multichain_gompertz.py`, `summarize_chain_ess.py`, `check_gompertz_quadrature.py`, `supplement_hmc_per_trajectory_ess.csv` |
| Residual regressor, GP comparator and direct CT regression (Section 4.2) | `01_core_hmc_and_residual/` | `nlstt_population_residual_pipeline.py`, `compare_grouped_gp.py`, `compare_direct_and_residual.py` |
| Matched primary-cohort benchmark, Table 2 (persistence, damped log-linear, population-informed Gompertz, direct CT regression, GP, Gompertz + residual) | `02_primary_cohort_benchmarks/` | `run.py`, `metrics.csv`, `paired_patient_bootstrap.csv` |
| Paired differences, challenging cases (Table 5), growth-stratum differences (Table 4), feature ablation (Table 3), noise and prior sensitivity, normalized interval widths | `03_primary_cohort_statistics/` | `recompute.py`, `paired_*.csv`, `challenge.csv`, `remaining.csv`, `noise_prior_sensitivity/`, `normalized_interval_widths.csv` |
| Growth-event evaluation, stratum diagnostics (Supplementary Tables S2–S3), fold-level calibration (Supplementary Table S4), feature ablation before and after calibration (Supplementary Table S5), patient-level calibration | `04_growth_strata_events_calibration/` | `analyze.py`, `events.csv`, `strata.csv`, `folds.csv`, `features.csv`, `patient_max.csv` |
| Persistence-reference ablation (Appendix) | `05_persistence_reference_ablation/` | `run_persistence_residual.py`, `metrics.csv`, `paired.csv` |
| Same-source patient-disjoint confirmation cohort (501 test trajectories), cohort composition | `06_confirmation_cohort/` | `protocol.txt`, `prepare.py`, `predict.py`, `score.py`, `unified_test_metrics.csv` |
| Direct CT regression and persistence on the confirmation cohort | `06_confirmation_cohort/direct_regression_and_persistence/` | `run.py`, `comparison.csv`, `paired.csv` |
| Five additional patient-disjoint draws | `06_confirmation_cohort/additional_patient_draws/` | `run.py`, `aggregate/` |
| Signed and equal-tailed calibration sensitivity | `06_confirmation_cohort/alternative_calibration_rules/` | `run.py`, `equal_tailed.py` |
| 8,603-trajectory MAP robustness analysis | `07_map_8603_robustness/` | `run_nlstt_8603_map_robustness.py`, summary CSVs |
| NLSTx diameter analysis by malignancy status, paired bootstrap, directional errors | `08_nlstx_malignancy/` | `compare.py`, `subgroups.py`, `revise.py`, `metrics.csv`, `subgroup_metrics.csv`, `directional_errors.csv` |
| NLSTSeg lesion-linkage feasibility audit | `09_nlstseg_linkage_audit/` | `audit_nlstseg_candidates.py` (code only) |
| Supplementary Material (Supplementary Tables S1–S5, Supplementary Fig. S1) | `supplementary/` | `supplementary.pdf`, `supplementary.tex` |

## Exploratory analyses not reported in the manuscript

`10_exploratory_not_reported/adaptive_intervals/` contains an exploratory
comparison of adaptive (width-scaled) conformal intervals that was run during
revision but is not reported in the manuscript. It is included for
transparency.

## Requirements

Python 3.10 or later with NumPy, SciPy, and pandas. See `../requirements.txt`.

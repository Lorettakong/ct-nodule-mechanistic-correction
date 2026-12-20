NLSTt patient-disjoint confirmation, same source as model development (2026-12-17)

The original 8,603-trajectory eligible pool had 4,228 patients. The union of
auditable development cohorts excluded 1,587 patients, leaving 2,641 patients
and 4,533 trajectories. The locked analysis included 981 trajectories across
577 patients: fitting 303/176, calibration 177/96, testing 501/305. Patient
intersections among the splits and with the audited development cohorts were
empty. All 501 test trajectories were used in the earlier 8,603-trajectory MAP
analysis. This is a same-source confirmation of the eight-feature Bayesian
pipeline, not an external or wholly unseen-data validation.

The residual correction reduced log RMSE relative to Bayesian Gompertz but
did not establish a lower log RMSE than the matched GP. Its coverage was
lower than the GP's, with shorter intervals and a lower interval score.
Calibration expansion was zero for both the correction and GP because the
calibration-score quantile was zero. The correction interval therefore
remained its raw interval and its observed 98.8% coverage exceeds the nominal
95% level. The uncorrected Gompertz intervals did expand.

The random draw was made within the patient-filtered pool. None of the 262
rapid-growth trajectories survived patient exclusion. There were 39
decreasing, 394 stable and 68 slow-growth trajectories in the test set.
Interpretation is limited to the sampled case mix. No performance estimates
are available for rapid-growth trajectories under this exclusion criterion.

Method details and the outcome-separated workflow are in protocol.txt and
code/. Use the original working environment to rerun because ID-containing
manifests, individual records, development filenames and predictions are
omitted. test_metrics.csv distinguishes raw and calibrated outputs.
paired_patient_bootstrap.csv gives proposed-minus-comparator differences;
coverage is a fraction (multiply by 100 for percentage points).
numerical_qc.json reports the grid and independent HMC checks.

To rerun in the existing workspace, work from a fresh run directory with the
same directory layout as work/nonoverlap and existing dependencies under
work/bspc-revision: run prepare.py, predict.py, then score.py. prepare.py
creates a local locked/ directory and refuses to overwrite an existing one.

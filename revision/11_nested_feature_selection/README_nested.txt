Retrospective nested feature-set selection sensitivity (Supplementary Table S15)

Source: Lorettakong/ct-nodule-mechanistic-correction, tag v2.0-revision.
Run from the extracted directory. Python 3 with NumPy, SciPy, pandas.
Recorded runtime: NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3.

Input files (obtain from the tagged repository, in this directory):
data/nlstt_processed/nlstt_three_scan_volume_model_input.csv
data/nlstt_processed/nlstt_three_scan_volume_long_with_metadata.csv
outputs_nlstt_validation/holdout_results_all_patients.csv
revision/01_core_hmc_and_residual/hmc_multichain_diagnostics.csv
No per-trajectory data are included in this package.

OPENBLAS_NUM_THREADS=1 python reproduce_hmc.py
OPENBLAS_NUM_THREADS=1 python run_nested_feature_selection.py --holdout holdout_results_all_patients.csv --metadata nlstt_three_scan_volume_long_with_metadata.csv --revised-hmc revised_gompertz_regenerated.csv --output results_reproduced

The HMC reconstruction extracts the original sampling and quantile functions from
the archived source files, reproduces float32 log-volume preprocessing, preserves
the original sorted 300 IDs and seed, and checks the regenerated diagnostics
against the archived diagnostics. Acceptance rates matched to floating-point
precision; maximum absolute R-hat discrepancy was 8.8e-6. The regenerated HMC
predictions reproduce all Table S6 fixed-feature metrics within 1.3e-7.
The four fixed/nested configurations use the same five patient partitions
and four-fold grouped inner CV, unchanged candidate grids and expansion-only
log-scale calibration. The revised feature ablation uses exp(reference log
point) for the volume feature and its relative-width denominator.
The aggregate results/ directory contains fold selections and pooled metrics
from the actual run. Fold numbers are one-based. This is a retrospective
sensitivity analysis, not independent validation.

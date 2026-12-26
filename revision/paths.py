"""Shared locations for the revision scripts.

Every script in revision/ reads its inputs from the repository and writes
regenerated per-trajectory files to revision/outputs/ (not tracked by git).
Set BSPC_REPO or BSPC_OUTPUTS to use other locations.

See revision/README.md for the run order and the results each step reproduces.
"""
import os
from pathlib import Path

REVISION = Path(__file__).resolve().parent
REPO = Path(os.environ.get("BSPC_REPO", REVISION.parent))
OUTPUTS = Path(os.environ.get("BSPC_OUTPUTS", REVISION / "outputs"))

CORE = REVISION / "01_core_hmc_and_residual"
PRIMARY_BENCHMARK_SCRIPT = REVISION / "02_primary_cohort_benchmarks" / "run.py"
CONFIRMATION = REVISION / "06_confirmation_cohort"
LOCKED = CONFIRMATION / "locked"

HOLDOUT = REPO / "outputs_nlstt_validation" / "holdout_results_all_patients.csv"
METADATA = REPO / "data" / "nlstt_processed" / "nlstt_three_scan_volume_long_with_metadata.csv"
MODEL_INPUT = REPO / "data" / "nlstt_processed" / "nlstt_three_scan_volume_model_input.csv"
ELIGIBLE_POOL = REPO / "data" / "nlstt_processed" / "nlstt_three_scan_all_eligible_summary.csv"

HMC_FORECASTS = OUTPUTS / "hmc" / "revised_gompertz.csv"
MATCHED_PREDICTIONS = OUTPUTS / "matched" / "out_of_fold_predictions.csv"
MATCHED_FOLD_AUDIT = OUTPUTS / "matched" / "fold_audit.csv"
PRIMARY_BENCHMARKS = OUTPUTS / "primary_benchmarks"
MAP_PATIENT_LEVEL = OUTPUTS / "map" / "nlstt_8603_map_patient_level.csv"

_MADE_BY = {
    HMC_FORECASTS: "01_core_hmc_and_residual/run_multichain_gompertz.py (step 1)",
    MATCHED_PREDICTIONS: "01_core_hmc_and_residual/compare_direct_and_residual.py (step 2)",
    MATCHED_FOLD_AUDIT: "01_core_hmc_and_residual/compare_direct_and_residual.py (step 2)",
    PRIMARY_BENCHMARKS / "predictions_local.csv": "02_primary_cohort_benchmarks/run.py (step 3)",
    MAP_PATIENT_LEVEL: "07_map_8603_robustness/run_nlstt_8603_map_robustness.py (step 4)",
}


def require(path):
    """Return path, or stop with a message naming the step that creates it."""
    path = Path(path)
    if not path.exists():
        step = _MADE_BY.get(path, "an earlier step; see revision/README.md")
        raise SystemExit(f"Missing input: {path}\nCreate it first with {step}.")
    return path

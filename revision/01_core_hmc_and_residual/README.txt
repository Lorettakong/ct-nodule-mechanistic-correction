BSPC revision: HMC and patient-disjoint validation (first stage)

This draft code was checked with Python, PyTorch, NumPy, SciPy, pandas and
Matplotlib. It uses the original NLSTt-300 input and original NLS summaries.
The archive includes code only.

HMC.py adds the softplus change-of-variables adjustment to the historical
sampler. run_revised_hmc.py saves posterior draws, latent-volume intervals
and observation-level prediction intervals. The latter are obtained from
Gaussian mixture quantiles in log-volume space at the third scan.

Run the sampler with:
  python run_revised_hmc.py --cohort COHORT_CSV --nls-dir NLS_DIRECTORY --output NEW_HMC_DIRECTORY

Append --id TRAJECTORY_ID for a pilot. The default short single-chain
configuration is retained for controlled checks on the historical setup.
For independent runs, use separate output directories and distinct --seed
values. Choose production warmup and draw counts using sampling diagnostics.

Verify the HMC density and patient separation using the historical table:
  python verify_first_stage.py --holdout ORIGINAL_HOLDOUT_CSV --metadata LONG_METADATA_CSV

Once a full corrected HMC run is ready, run grouped calibration:
  python nlstt_population_residual_pipeline.py --holdout ORIGINAL_HOLDOUT_CSV --metadata LONG_METADATA_CSV --revised-hmc NEW_HMC_DIRECTORY/revised_gompertz.csv --output NEW_EVALUATION_DIRECTORY

The holdout CSV is the committed NLSTt-300 holdout table. The metadata CSV
is nlstt_three_scan_volume_long_with_metadata.csv. Output directories must
be new. For an integration check only, replace the --revised-hmc argument
with --legacy-smoke-test. The grouped stage rotates one of the five subject
folds into calibration and one into outer testing. The other three folds
are available for inner tuning and training.

The split audit and results are provisional pending full-cohort sampling
diagnostics, the matched GP interval comparison, patient-cluster inference
and manuscript reconciliation.

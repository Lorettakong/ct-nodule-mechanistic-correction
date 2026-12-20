#!/usr/bin/env python3
"""Run corrected NLSTt Gompertz HMC using the original cohort and NLS starts."""

import argparse
import contextlib
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

import HMC
from Datasets import split_patient_train_holdout


def observation_quantile(latent_log, sigma, probability):
    """Quantile of the equally weighted mixture for a future log observation."""
    offset = sigma * ndtri(probability)
    if latent_log.min() == latent_log.max():
        return float(latent_log[0] + offset)
    return brentq(
        lambda value: ndtr((value - latent_log) / sigma).mean() - probability,
        float(latent_log.min() + offset),
        float(latent_log.max() + offset),
    )


def analyze_trajectory(trajectory_id, args, config, out):
    data = split_patient_train_holdout(str(args.cohort), patient_id=trajectory_id)
    t, y = data["t_train"], data["y_train"]
    if len(t) != 2:
        raise ValueError(f"Expected two pre-holdout scans for {trajectory_id}")
    t0 = float(t.flatten()[0])
    init = HMC.load_nls_init_if_available(config, trajectory_id)
    if init is None:
        raise ValueError(f"Missing NLS initialization for {trajectory_id}")

    HMC.set_seed(config.seed)
    model = HMC.BayesianGompertz(init["alpha"], init["beta"], init["y0_obs"])
    with contextlib.redirect_stdout(io.StringIO()):
        draws = HMC.hmc_sample_single_patient(model, t, y, t0, config)
    for parameter in ("alpha", "beta", "y0"):
        if not np.isfinite(draws[parameter]).all():
            raise ValueError(f"Nonfinite draws for {trajectory_id}: {parameter}")

    dt = data["holdout_t"] - t0
    a, b, y0 = (draws[k] for k in ("alpha", "beta", "y0"))
    latent_log = y0 * np.exp(-b * dt) - a * np.expm1(-b * dt) / b
    observed_log_bounds = [
        observation_quantile(latent_log, config.sigma_d, q) for q in (0.025, 0.975)
    ]
    latent = np.exp(latent_log)
    obs_lo, obs_hi = np.exp(observed_log_bounds)
    latent_lo, latent_hi = np.quantile(latent, [0.025, 0.975])
    obs_y, obs_v = data["holdout_y"], data["holdout_V"]
    values = {
        "patient_id": trajectory_id,
        "holdout_y_obs": obs_y,
        "holdout_V_obs": obs_v,
        "gompertz_bayes_pred_y": latent_log.mean(),
        "gompertz_bayes_pred_V": latent.mean(),
        "future_observation_mean_V": latent.mean() * math.exp(0.5 * config.sigma_d**2),
        "gompertz_bayes_interval_low_V": obs_lo,
        "gompertz_bayes_interval_high_V": obs_hi,
        "gompertz_bayes_interval_width_V": obs_hi - obs_lo,
        "gompertz_bayes_covered_95CI_V": int(obs_lo <= obs_v <= obs_hi),
        "latent_interval_low_V": latent_lo,
        "latent_interval_high_V": latent_hi,
        "accept_rate": draws["accept_rate"],
        "draw_count": len(latent_log),
    }
    np.savez_compressed(out / f"hmc_samples_{trajectory_id}.npz", **draws, latent_log=latent_log)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--nls-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--id", action="append", help="Repeat to run a pilot subset")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--draws", default=300, type=int)
    parser.add_argument("--warmup", default=100, type=int)
    parser.add_argument("--sigma", default=0.2, type=float)
    args = parser.parse_args()
    if args.warmup < 0 or args.draws < 2 or args.sigma <= 0:
        parser.error("Requires nonnegative warmup, at least two draws and positive sigma")
    ids = HMC.get_available_patient_ids(str(args.cohort), keep_only_ok=True)
    chosen = args.id if args.id is not None else ids
    if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(ids):
        parser.error("Trajectory IDs must be unique and present in the cohort")
    config = HMC.HMCConfig(
        csv_path=str(args.cohort),
        nls_dir=str(args.nls_dir),
        use_map_init=False,
        use_nls_init=True,
        num_samples=args.warmup + args.draws,
        burn_in=args.warmup,
        sigma_d=args.sigma,
        seed=args.seed,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for trajectory_id in chosen:
        rows.append(analyze_trajectory(trajectory_id, args, config, args.output))
        print(f"Finished {len(rows)}/{len(chosen)}", flush=True)
    pd.DataFrame(rows).to_csv(args.output / "revised_gompertz.csv", index=False)


if __name__ == "__main__":
    main()

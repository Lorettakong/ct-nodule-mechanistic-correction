"""Batched independent HMC chains in standardized log-prior coordinates."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

from Datasets import split_patient_train_holdout
from run_revised_hmc import observation_quantile


def potential(z, delta, early, sigma, scale):
    a = 0.2 * np.exp(scale * z[..., 0])
    b = 0.05 * np.exp(scale * z[..., 1])
    y0 = early[:, 0, None] + 0.5 * z[..., 2]
    t = delta[:, None]
    attenuation = np.exp(-b * t)
    integral = -np.expm1(-b * t) / b
    r0 = (y0 - early[:, 0, None]) / sigma
    r1 = (y0 * attenuation + a * integral - early[:, 1, None]) / sigma
    gradient = z.copy()
    gradient[..., 0] += (r1 / sigma) * a * integral * scale
    gradient[..., 1] += (r1 / sigma) * (a * (t * attenuation - integral) - y0 * b * t * attenuation) * scale
    gradient[..., 2] += (r0 + r1 * attenuation) / (2 * sigma)
    energy = 0.5 * (np.sum(z**2, axis=-1) + r0**2 + r1**2)
    return energy, gradient


def sample(delta, early, args):
    rng = np.random.default_rng(args.seed)
    shape = (len(early), 4, 3)
    z = rng.normal(size=shape)
    energy, gradient = potential(z, delta, early, args.sigma, args.prior_scale)
    samples = np.empty((len(early), 4, args.draws, 3))
    accepted = np.zeros(shape[:2], dtype=int)
    for i in range(args.warmup + args.draws):
        # Jitter the integration time to avoid resonances in near-Gaussian directions.
        step = args.step * rng.uniform(0.8, 1.2)
        momentum = rng.normal(size=shape)
        proposal = z.copy()
        p = momentum - 0.5 * step * gradient
        for j in range(12):
            proposal += step * p
            new_energy, new_gradient = potential(proposal, delta, early, args.sigma, args.prior_scale)
            p -= (0.5 if j == 11 else 1.0) * step * new_gradient
        log_ratio = energy - new_energy + 0.5 * np.sum(momentum**2 - p**2, axis=-1)
        accept = np.log(rng.uniform(size=shape[:2])) < log_ratio
        z = np.where(accept[..., None], proposal, z)
        gradient = np.where(accept[..., None], new_gradient, gradient)
        energy = np.where(accept, new_energy, energy)
        if i >= args.warmup:
            samples[:, :, i - args.warmup, :] = z
            accepted += accept
    return samples, accepted / args.draws


def split_rhat(chains):
    n = chains.shape[1] // 2
    split = np.concatenate((chains[:, :n], chains[:, -n:]), axis=0)

    def rank_rhat(draws):
        ranks = rankdata(draws, axis=None).reshape(draws.shape)
        standardized = ndtri((ranks - 0.375) / (draws.size + 0.25))
        within = np.var(standardized, axis=1, ddof=1).mean()
        between = n * np.var(standardized.mean(axis=1), ddof=1)
        return np.sqrt(((n - 1) * within + between) / (n * within)) if within > 0 else np.inf

    return max(rank_rhat(split), rank_rhat(np.abs(split - np.median(split))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=1500)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--prior-scale", type=float, default=0.5)
    parser.add_argument("--step", type=float, default=0.125)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--id", action="append")
    args = parser.parse_args()
    if args.draws < 10 or args.warmup < 0 or min(args.sigma, args.prior_scale, args.step) <= 0:
        parser.error("Requires at least ten draws, nonnegative warmup and positive scales")
    ids = args.id or sorted(pd.read_csv(args.cohort, dtype={"patient_id": str}).patient_id.unique())
    if len(set(ids)) != len(ids):
        parser.error("Duplicate trajectory ID")
    loaded = [split_patient_train_holdout(str(args.cohort), patient_id=i) for i in ids]
    times = np.stack([d["t_train"].numpy().ravel() for d in loaded]).astype(float)
    early = np.stack([d["y_train"].numpy().ravel() for d in loaded]).astype(float)
    future = np.array([d["holdout_t"] for d in loaded]) - times[:, 0]
    delta = times[:, 1] - times[:, 0]
    if not np.isfinite(early).all() or not np.all((delta > 0) & (future > delta)):
        raise ValueError("Expected two finite observations and a later third scan")
    samples, acceptance = sample(delta, early, args)
    alpha = 0.2 * np.exp(args.prior_scale * samples[..., 0])
    beta = 0.05 * np.exp(args.prior_scale * samples[..., 1])
    y0 = early[:, 0, None, None] + 0.5 * samples[..., 2]
    dt = future[:, None, None]
    latent = y0 * np.exp(-beta * dt) - alpha * np.expm1(-beta * dt) / beta
    rows, diagnostics = [], []
    for i, pid in enumerate(ids):
        draws = latent[i].ravel()
        lo, hi = np.exp([observation_quantile(draws, args.sigma, q) for q in (0.025, 0.975)])
        vol = loaded[i]["holdout_V"]
        rows.append({
            "patient_id": pid, "holdout_y_obs": loaded[i]["holdout_y"], "holdout_V_obs": vol,
            "gompertz_bayes_pred_y": draws.mean(), "gompertz_bayes_pred_V": np.exp(draws).mean(),
            "gompertz_bayes_interval_low_V": lo, "gompertz_bayes_interval_high_V": hi,
            "gompertz_bayes_interval_width_V": hi - lo,
            "gompertz_bayes_covered_95CI_V": int(lo <= vol <= hi),
        })
        diagnostics.append({
            "patient_id": pid, "min_chain_acceptance": acceptance[i].min(),
            **{f"rhat_{key}": split_rhat(value[i]) for key, value in
               {"alpha": alpha, "beta": beta, "y0": y0, "forecast": latent}.items()},
        })
    args.output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(rows).to_csv(args.output / "revised_gompertz.csv", index=False)
    results = pd.DataFrame(diagnostics)
    results.to_csv(args.output / "diagnostics.csv", index=False)
    np.savez_compressed(args.output / "chains.npz", ids=ids, alpha=alpha, beta=beta, y0=y0, forecast=latent)
    print(results.drop(columns="patient_id").describe().loc[["min", "50%", "max"]].to_string())


if __name__ == "__main__":
    main()

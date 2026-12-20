"""Compare GP and Gompertz prediction intervals on identical subject splits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm

from nlstt_population_residual_pipeline import (
    conformal_quantile, interval_score, load_frame, make_outer_folds_from_groups,
    rbf_kernel, standardize_apply, standardize_fit, tune_candidate_and_lambda,
    fit_predict_candidate, BASE_FEATURES,
)


def gp_fit_predict(x_train, y_train, x_eval, length, noise):
    mu, sd = standardize_fit(x_train)
    x_train, x_eval = standardize_apply(x_train, mu, sd), standardize_apply(x_eval, mu, sd)
    gamma = 0.5 / length**2
    covariance = rbf_kernel(x_train, x_train, gamma)
    covariance.flat[::len(covariance) + 1] += noise**2
    factor = cho_factor(covariance)
    cross = rbf_kernel(x_train, x_eval, gamma)
    centered = y_train - y_train.mean()
    mean = y_train.mean() + cross.T @ cho_solve(factor, centered)
    variance = 1 + noise**2 - np.sum(cross * cho_solve(factor, cross), axis=0)
    if np.any(variance <= 0):
        raise ValueError("GP predictive variance must be positive")
    width = norm.ppf(0.975) * np.sqrt(variance)
    return mean, mean - width, mean + width


def select_gp(x, y, subjects):
    folds = make_outer_folds_from_groups(subjects, 4)
    best = (np.inf, None, None)
    for length in (0.5, 1, 2, 5):
        for noise in (0.05, 0.1, 0.2, 0.5):
            prediction = np.empty(len(y))
            for fold in np.unique(folds):
                test = folds == fold
                prediction[test] = gp_fit_predict(x[~test], y[~test], x[test], length, noise)[0]
            result = (np.mean((prediction - y)**2), length, noise)
            if result[0] < best[0]:
                best = result
    return best[1:]


def evaluate(df, residual_features=None, gp_features=None):
    groups = df.subject_id.to_numpy(str)
    folds = make_outer_folds_from_groups(groups, 5)
    y = df.holdout_y_obs.to_numpy(float)
    v = df.holdout_V_obs.to_numpy(float)
    gp = df[["logV0", "logV1", "train_log_growth", "train_abs_log_growth", "train_volume_ratio",
             "baseline_volume", "followup_volume", "mean_train_volume"]].copy()
    gp["log_ratio"] = gp["train_log_growth"]
    # The source GP uses scan-year deltas. The analysis cohort has times 0, 1 and 2.
    gp["dt12"], gp["time_span"] = 1.0, 2.0
    x_gp = gp.to_numpy(float) if gp_features is None else df[gp_features].to_numpy(float)
    x_resid = df[BASE_FEATURES if residual_features is None else residual_features].to_numpy(float)
    bg_log = df.gompertz_bayes_pred_y.to_numpy(float)
    bg_vol = df.gompertz_bayes_pred_V.to_numpy(float)
    bg_lo = np.log(df.gompertz_bayes_interval_low_V.to_numpy(float))
    bg_hi = np.log(df.gompertz_bayes_interval_high_V.to_numpy(float))
    output = []
    audit = []
    for fold in np.unique(folds):
        test = folds == fold
        cal = folds == ((fold + 1) % 5)
        train = ~(test | cal)
        ev = cal | test
        length, noise = select_gp(x_gp[train], y[train], groups[train])
        gp_log, gp_lo, gp_hi = gp_fit_predict(x_gp[train], y[train], x_gp[ev], length, noise)
        residual = y - bg_log
        best = tune_candidate_and_lambda(x_resid[train], residual[train], -residual[train], groups[train])
        correction = best["lambda"] * fit_predict_candidate(
            best["candidate"], x_resid[train], residual[train], x_resid[ev]
        )[0]
        corr_log = bg_log[ev] + correction
        methods = (
            ("GP", gp_log, np.exp(gp_log), gp_lo, gp_hi),
            ("Gompertz", bg_log[ev], bg_vol[ev], bg_lo[ev], bg_hi[ev]),
            ("Gompertz + residual", corr_log, np.exp(corr_log), bg_lo[ev] + correction, bg_hi[ev] + correction),
        )
        for name, pred_log, pred_vol, lo, hi in methods:
            use_cal, use_test = cal[ev], test[ev]
            scores = np.maximum.reduce([lo[use_cal] - y[cal], y[cal] - hi[use_cal], np.zeros(cal.sum())])
            q = conformal_quantile(scores)
            audit.append({"fold": fold, "method": name, "calibration_log_expansion": q,
                          "gp_length": length, "gp_noise": noise,
                          "residual_model": best["candidate"].name, "residual_lambda": best["lambda"]})
            for label, expansion in (("raw", 0.0), ("calibrated", q)):
                low, high = np.exp(lo[use_test] - expansion), np.exp(hi[use_test] + expansion)
                output.append(pd.DataFrame({
                    "trajectory_id": df.patient_id[test].to_numpy(), "subject_id": groups[test],
                    "growth_class": df.growth_class[test].to_numpy(), "fold": fold,
                    "method": name, "interval": label, "pred_log": pred_log[use_test],
                    "pred_volume": pred_vol[use_test], "observed_volume": v[test],
                    "interval_low": low, "interval_high": high, "sq_log": (pred_log[use_test] - y[test])**2,
                    "abs_vol": np.abs(pred_vol[use_test] - v[test]), "covered": (low <= v[test]) & (v[test] <= high),
                    "width": high - low, "score": [interval_score(o, l, h) for o, l, h in zip(v[test], low, high)],
                }))
    return pd.concat(output, ignore_index=True), pd.DataFrame(audit)


def cluster_comparisons(predictions, seed=20261215, draws=5000, baselines=("GP", "Gompertz")):
    calibrated = predictions[predictions.interval == "calibrated"]
    methods = (*baselines, "Gompertz + residual")
    metrics = ("sq_log", "abs_vol", "covered", "width", "score")
    groups = calibrated.groupby(["subject_id", "method"], sort=True)
    totals = groups[list(metrics)].sum().unstack().reindex(columns=pd.MultiIndex.from_product([metrics, methods]))
    totals = totals.to_numpy(float).reshape(-1, len(metrics), len(methods))
    counts = groups.size().unstack().loc[:, list(methods)].to_numpy(int)
    if not np.all(counts == counts[:, :1]):
        raise ValueError("Subject trajectories must match across comparisons")
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(totals), np.full(len(totals), 1 / len(totals)), size=draws)
    boot = (weights @ totals.reshape(len(totals), -1) / (weights @ counts[:, :1])).reshape(draws, len(metrics), len(methods))
    observed = totals.sum(axis=0) / counts[:, :1].sum()
    boot[:, 0] = np.sqrt(boot[:, 0])
    observed[0] = np.sqrt(observed[0])
    rows = []
    for index, baseline in enumerate(baselines):
        for j, metric in enumerate(("log_rmse", "vol_mae", "coverage", "width", "interval_score")):
            lo, hi = np.quantile(boot[:, j, -1] - boot[:, j, index], [0.025, 0.975])
            rows.append({"baseline": baseline, "metric": metric, "difference": observed[j, -1] - observed[j, index],
                         "lower_95": lo, "upper_95": hi})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("holdout", "metadata", "revised-hmc", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    predictions, audit = evaluate(load_frame(args.holdout, args.metadata, args.revised_hmc))
    metrics = predictions.groupby(["method", "interval"])[["sq_log", "abs_vol", "covered", "width", "score"]].mean()
    metrics["sq_log"] = np.sqrt(metrics["sq_log"])
    metrics = metrics.rename(columns={"sq_log": "log_rmse", "abs_vol": "vol_mae", "covered": "coverage"})
    args.output.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(args.output / "comparison.csv")
    predictions.to_csv(args.output / "out_of_fold_predictions.csv", index=False)
    audit.to_csv(args.output / "fold_audit.csv", index=False)
    cluster_comparisons(predictions).to_csv(args.output / "paired_subject_bootstrap.csv", index=False)
    print(metrics.to_string())

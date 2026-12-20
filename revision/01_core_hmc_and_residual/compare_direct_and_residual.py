"""Compare direct prediction and Gompertz correction with matched early features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from compare_grouped_gp import cluster_comparisons, evaluate
from nlstt_population_residual_pipeline import (
    BASE_FEATURES, candidate_grid, conformal_quantile, fit_predict_candidate,
    interval_score, load_frame, make_outer_folds_from_groups,
)


def fit_direct(x, y, subjects, evaluation):
    """Tune the same regression families and shrinkage around a fitted mean."""
    folds = make_outer_folds_from_groups(subjects, 4)
    shrinkage = np.linspace(0, 1.5, 31)
    candidates = candidate_grid()
    inner_means = np.empty(len(y))
    for fold in np.unique(folds):
        test = folds == fold
        inner_means[test] = y[~test].mean()
    best_loss = np.inf
    for candidate in candidates:
        out = np.empty(len(y))
        for fold in np.unique(folds):
            test = folds == fold
            fit = ~test
            out[test], _ = fit_predict_candidate(
                candidate, x[fit], y[fit] - inner_means[test][0], x[test]
            )
        errors = inner_means[:, None] + out[:, None] * shrinkage - y[:, None]
        losses = np.mean(errors**2, axis=0)
        i = np.argmin(losses)
        if losses[i] < best_loss - 1e-12:
            best_loss = losses[i]
            best_candidate, best_lambda = candidate, shrinkage[i]
    mean = y.mean()
    correction, _ = fit_predict_candidate(best_candidate, x, y - mean, evaluation)
    return mean + best_lambda * correction, best_candidate.name, best_lambda


def direct_predictions(frame, features):
    x = frame[features].to_numpy(float)
    y = frame.holdout_y_obs.to_numpy(float)
    observed = frame.holdout_V_obs.to_numpy(float)
    subjects = frame.subject_id.to_numpy(str)
    folds = make_outer_folds_from_groups(subjects, 5)
    results, audit = [], []
    for fold in np.unique(folds):
        test = folds == fold
        cal = folds == (fold + 1) % 5
        fit = ~(test | cal)
        evaluation = cal | test
        pred, name, lam = fit_direct(x[fit], y[fit], subjects[fit], x[evaluation])
        radius = conformal_quantile(np.abs(pred[cal[evaluation]] - y[cal]))
        point = pred[test[evaluation]]
        low, high = np.exp(point - radius), np.exp(point + radius)
        vol = observed[test]
        results.append(pd.DataFrame({
            "trajectory_id": frame.patient_id[test].to_numpy(), "subject_id": subjects[test],
            "fold": fold, "method": "Direct CT regression", "interval": "calibrated",
            "pred_log": point, "pred_volume": np.exp(point), "observed_volume": vol,
            "interval_low": low, "interval_high": high, "sq_log": (point - y[test])**2,
            "abs_vol": np.abs(np.exp(point) - vol), "covered": (low <= vol) & (vol <= high),
            "width": high - low, "score": [interval_score(o, l, h) for o, l, h in zip(vol, low, high)],
        }))
        audit.append({"fold": fold, "model": name, "shrinkage": lam, "log_radius": radius})
    return pd.concat(results, ignore_index=True), pd.DataFrame(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("holdout", "metadata", "revised-hmc", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    data = load_frame(args.holdout, args.metadata, args.revised_hmc)
    early = BASE_FEATURES[:8]
    existing, audit = evaluate(data, residual_features=early, gp_features=early)
    direct, direct_audit = direct_predictions(data, early)
    predictions = pd.concat([existing, direct], ignore_index=True)
    calibrated = predictions[predictions.interval.eq("calibrated")]
    metrics = calibrated.groupby("method")[["sq_log", "abs_vol", "covered", "width", "score"]].mean()
    metrics["sq_log"] = np.sqrt(metrics["sq_log"])
    metrics = metrics.rename(columns={"sq_log": "log_rmse", "abs_vol": "vol_mae", "covered": "coverage"})
    contrasts = cluster_comparisons(
        predictions, baselines=("Direct CT regression", "GP", "Gompertz")
    )
    args.output.mkdir(parents=True, exist_ok=False)
    metrics.to_csv(args.output / "comparison.csv")
    contrasts.to_csv(args.output / "paired_subject_bootstrap.csv", index=False)
    predictions.to_csv(args.output / "out_of_fold_predictions.csv", index=False)
    audit.to_csv(args.output / "fold_audit.csv", index=False)
    direct_audit.to_csv(args.output / "direct_fold_audit.csv", index=False)
    print(metrics.to_string())
    print(contrasts.to_string(index=False))

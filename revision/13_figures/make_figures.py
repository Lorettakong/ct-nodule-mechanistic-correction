"""Regenerate the revised manuscript figures from fixed predictions.

Figures
  bspc_full_hmc_traces.png               Fig. 4  (HMC chains, fixed-seed trajectory)
  bspc_restored_illustrative_cases.png   Fig. 5  (four illustrative trajectories)
  bspc_revision_residual_diagnostics.png Fig. 6  (Gompertz residual diagnostics)
  bspc_full_coverage_width.png           Fig. 7  (coverage, width and score before/after calibration)
  bspc_restored_shrinkage.png            Fig. 8  (multiplier on the fitted correction)
  bspc_revision_case_examples.png        Fig. S1 (12 randomly sampled test trajectories)

Inputs
  --predictions  out_of_fold_predictions.csv from
                 01_core_hmc_and_residual/compare_direct_and_residual.py
  --fold-audit   fold_audit.csv from the same run
  --chains       chains.npz from 01_core_hmc_and_residual/run_multichain_gompertz.py
  The NLSTt metadata and the original illustrative case list are read from the
  repository (data/ and outputs_nlstt_validation/).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402
REPO = paths.REPO
SEED = 20261215
COLORS = {"GP": "#6b5294", "Gompertz": "#315b7d", "Gompertz + residual": "#ad582c"}


def load_inputs(predictions):
    pred = pd.read_csv(predictions)
    # Common back-transformation used throughout the manuscript (Eq. 17).
    pred["pred_volume"] = np.exp(pred.pred_log)
    pred["abs_vol"] = (pred.pred_volume - pred.observed_volume).abs()
    metadata = pd.read_csv(REPO / "data/nlstt_processed/nlstt_three_scan_volume_long_with_metadata.csv")
    g = pred.query("method == 'Gompertz' & interval == 'raw'").set_index("trajectory_id").sort_index()
    wide = metadata.pivot(index="trajectory_id", columns="study_year", values="V_obs_cm3").loc[g.index]
    assert len(wide) == 300
    return pred, metadata, g, wide


def hmc_traces(chains_path, out):
    with np.load(chains_path) as chains:
        selected = int(np.random.default_rng(SEED).integers(len(chains["ids"])))
        fig, axs = plt.subplots(2, 2, figsize=(8, 3.5), layout="constrained")
        for axis, key, label in zip(axs.flat, ("alpha", "beta", "y0", "forecast"),
                                    (r"$\alpha$", r"$\beta$", r"$y_0$", "Latent third-scan log-volume")):
            for k, chain in enumerate(chains[key][selected]):
                axis.plot(np.arange(1, len(chain) + 1), chain, lw=.42, alpha=.60, label=f"Chain {k+1}")
            axis.set_title(label, loc="left", fontsize=9)
            axis.tick_params(labelsize=7)
            axis.spines[["right", "top"]].set_visible(False)
        for a in axs[1]:
            a.set_xlabel("Retained iteration", fontsize=8)
        axs[0, 1].legend(ncol=2, fontsize=6, frameon=False)
        fig.savefig(out / "bspc_full_hmc_traces.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def illustrative_cases(pred, wide, out):
    grouped = pred[pred.interval.eq("calibrated")].set_index(["method", "trajectory_id"])
    cases = pd.read_csv(REPO / "outputs_nlstt_validation/paper_outputs_population_residual/"
                        "case_examples_selected_patients.csv").patient_id.tolist()
    assert len(cases) == 4
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.25))
    for i, (axis, key) in enumerate(zip(axs.flat, cases), 1):
        real = np.log(wide.loc[key].to_numpy(float))
        axis.plot([0, 1], real[:2], "o-", color="#444444", ms=4, label="Input CT")
        axis.plot(2, real[-1], "kx", ms=6, label="Held-out CT")
        for x, method, color in [(2.14, "Gompertz", "#315b7d"), (2.31, "Gompertz + residual", "#ad582c")]:
            r = grouped.loc[method, key]
            axis.vlines(x, np.log(r.interval_low), np.log(r.interval_high), color=color, lw=1.3)
            axis.plot(x, r.pred_log, "o", color=color, ms=4, label=method)
        label = str(grouped.loc["Gompertz", key].growth_class).replace("_", " ")
        axis.set_title(f"Case {i}: {label}", loc="left", fontsize=9)
        axis.set_xticks([0, 1, 2])
        axis.set_xlim(-.10, 2.50)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.22)
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", frameon=False, fontsize=8)
    fig.supxlabel("Study year", y=.085)
    fig.supylabel("Log volume", x=.02)
    fig.tight_layout(rect=[.03, .12, 1, 1], pad=.9)
    fig.savefig(out / "bspc_restored_illustrative_cases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def residual_diagnostics(g, wide, out):
    relative_width = g.width / g.pred_volume
    growth = np.log(wide[1] / wide[0])
    residual = np.log(g.observed_volume) - g.pred_log
    fig, axs = plt.subplots(1, 3, figsize=(9, 2.7), layout="constrained")
    for ax, x, title in zip(axs, [g.pred_log, growth, relative_width],
                            ["(a) Gompertz log point forecast", "(b) Two-scan log growth",
                             "(c) Relative interval width"]):
        ax.scatter(x, residual, s=11, alpha=.48, color="#315b7d", linewidth=0)
        ax.axhline(0, color="#555", lw=.8, ls="--")
        ax.set_xlabel(title, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.spines[["right", "top"]].set_visible(False)
    axs[0].set_ylabel("Observed minus predicted log-volume", fontsize=8)
    fig.savefig(out / "bspc_revision_residual_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def coverage_width(pred, out):
    style = {"font.family": "DejaVu Sans", "font.size": 8.5,
             "axes.spines.right": False, "axes.spines.top": False}
    with plt.rc_context(style):
        summary = pred.groupby(["method", "interval"])[["covered", "width", "score"]].mean()
        fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.0), layout="constrained")
        models = ("Bayesian Gompertz", "GP", "Gompertz + residual")
        for axis, metric, label in zip(axes, ("covered", "width", "score"),
                                       ("Empirical coverage (%)", "Mean width (cm³)", "Mean interval score (cm³)")):
            for i, (key, color) in enumerate(zip(("Gompertz", "GP", "Gompertz + residual"),
                                                 ("#315b7d", "#6b5294", "#ad582c"))):
                group = summary.loc[key, metric] * (100 if metric == "covered" else 1)
                axis.plot([group.raw, group.calibrated], [i, i], "-", color=color, lw=1.1)
                axis.plot(group.raw, i, "o", mfc="white", mec=color, ms=5)
                axis.plot(group.calibrated, i, "o", color=color, ms=5)
            axis.set_yticks(range(len(models)), models if metric == "covered" else [""] * len(models))
            axis.set_ylim(2.35, -.35)
            axis.set_xlabel(label)
            axis.grid(axis="x", color="#e7edf2")
        axes[0].axvline(95, ls="--", lw=.8, color="#555555")
        fig.savefig(out / "bspc_full_coverage_width.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def shrinkage(pred, g, fold_audit, out):
    grouped = pred[pred.interval.eq("calibrated")].set_index(["method", "trajectory_id"])
    corr = grouped.loc["Gompertz + residual"].reindex(g.index)
    audit = pd.read_csv(fold_audit)
    assert audit[audit.method.eq("Gompertz + residual")].residual_lambda.gt(0).all()
    h = corr.pred_log - g.pred_log
    scale = np.arange(0, 1.51, .05)
    forecasts = g.pred_log.to_numpy()[:, None] + h.to_numpy()[:, None] * scale
    y, v = np.log(g.observed_volume.to_numpy())[:, None], g.observed_volume.to_numpy()[:, None]
    rmse = np.sqrt(np.mean((forecasts - y) ** 2, axis=0))
    mae = np.mean(np.abs(np.exp(forecasts) - v), axis=0)
    assert np.isclose(rmse[20], np.sqrt(corr.sq_log.mean()))
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 2.65), layout="constrained")
    for a, error, ylabel in zip(ax, (rmse, mae), ("Log-volume RMSE", "Volume MAE (cm³)")):
        a.plot(scale, error, color="#315b7d", lw=1.6)
        a.axvline(1, ls="--", lw=.8, color="#ad582c")
        a.spines[["top", "right"]].set_visible(False)
        a.set_xlabel("Multiplier on fold-selected correction")
        a.set_ylabel(ylabel)
        a.grid(axis="y", alpha=.22)
    fig.savefig(out / "bspc_restored_shrinkage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def random_cases(pred, metadata, out):
    style = {"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
             "axes.spines.right": False, "axes.labelsize": 9, "axes.titlesize": 10,
             "savefig.dpi": 320, "savefig.facecolor": "white"}
    with plt.rc_context(style):
        data = pred[pred["interval"].eq("calibrated")]
        ids = sorted(data.trajectory_id.unique())
        chosen = np.random.default_rng(SEED).choice(ids, size=12, replace=False)
        fig, axs = plt.subplots(4, 3, figsize=(8.1, 7.4))
        for idx, (ax, id_) in enumerate(zip(axs.flat, chosen)):
            history = metadata[metadata.trajectory_id.eq(id_)].sort_values("study_year")
            ax.plot([0, 1], history.V_obs_cm3.iloc[:2], "o-", ms=3.4, lw=0.9, color="#444444")
            ax.plot(2, history.V_obs_cm3.iloc[-1], "x", ms=6, mew=1.6, color="#101010")
            for dx, (method, color) in zip([0.22, 0.40, 0.58], COLORS.items()):
                p = data[(data.trajectory_id == id_) & (data.method == method)].iloc[0]
                ax.vlines(2 + dx, p.interval_low, p.interval_high, color=color, lw=1.2)
                ax.plot(2 + dx, p.pred_volume, "o", color=color, ms=3.0)
            ax.set_title(f"({chr(97+idx)}) Case {idx+1}", loc="left", pad=2)
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlim(-0.12, 2.79)
            ax.set_xticks([0, 1, 2])
            ax.tick_params(labelsize=7, pad=2)
            ax.grid(axis="y", color="#edf0f2", lw=0.6)
        handles = [plt.Line2D([], [], marker="x", linestyle="none", color="#101010", label="Held-out CT")]
        handles += [plt.Line2D([], [], marker="o", color=c, label=k) for k, c in COLORS.items()]
        fig.subplots_adjust(left=0.11, right=0.99, bottom=0.14, top=0.97, wspace=0.43, hspace=0.48)
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
        fig.supxlabel("Study year (prediction intervals offset for visibility)", y=0.075, fontsize=9)
        fig.supylabel("Volume (cm³, logarithmic scale)", x=0.015, fontsize=9)
        fig.savefig(out / "bspc_revision_case_examples.png", bbox_inches="tight", pad_inches=0.13)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, default=paths.MATCHED_PREDICTIONS)
    parser.add_argument("--fold-audit", type=Path, default=paths.MATCHED_FOLD_AUDIT)
    parser.add_argument("--chains", type=Path, default=paths.OUTPUTS / "hmc" / "chains.npz")
    parser.add_argument("--output", type=Path, default=paths.OUTPUTS / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    pred, metadata, g, wide = load_inputs(args.predictions)
    hmc_traces(args.chains, args.output)
    illustrative_cases(pred, wide, args.output)
    residual_diagnostics(g, wide, args.output)
    coverage_width(pred, args.output)
    shrinkage(pred, g, args.fold_audit, args.output)
    random_cases(pred, metadata, args.output)


if __name__ == "__main__":
    main()

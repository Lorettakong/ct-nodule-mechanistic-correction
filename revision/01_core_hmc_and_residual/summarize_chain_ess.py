"""Rank-normalized bulk and indicator-tail ESS for stored independent chains."""

import argparse

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata


def effective_size(split):
    m, n = split.shape
    centered = split - split.mean(axis=1, keepdims=True)
    frequency = np.fft.rfft(centered, n=2*n, axis=1)
    acov = np.fft.irfft(frequency * frequency.conj(), n=2*n, axis=1)[:, :n] / n
    within = acov[:, 0].mean() * n / (n - 1)
    var_plus = within * (n - 1) / n + split.mean(axis=1).var(ddof=1)
    if var_plus <= 0:
        return np.nan
    rho = 1 - (within - acov.mean(axis=0)) / var_plus
    rho[0] = 1
    d = n // 2
    paired = rho[:2*d].reshape(d, 2).sum(axis=1)
    stop = np.flatnonzero(paired <= 0)
    paired = paired[:stop[0]] if len(stop) else paired
    tau = -1 + 2*np.minimum.accumulate(paired).sum()
    return m*n / max(tau, 1 / np.log10(m*n))


def diagnostics(chains):
    n = chains.shape[1] // 2
    split = np.concatenate((chains[:, :n], chains[:, -n:]), axis=0)
    ranks = rankdata(split, axis=None).reshape(split.shape)
    normal = ndtri((ranks - 0.375) / (split.size + 0.25))
    lo, hi = np.quantile(split, [0.05, 0.95])
    return effective_size(normal), min(effective_size(split <= lo), effective_size(split >= hi))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chains", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = []
    with np.load(args.chains) as data:
        arrays = {key: data[key] for key in ("alpha", "beta", "y0", "forecast")}
        for i, pid in enumerate(data["ids"]):
            for key, values in arrays.items():
                bulk, tail = diagnostics(values[i])
                rows.append({"patient_id": pid, "quantity": key, "ess_bulk": bulk, "ess_tail": tail})
    result = pd.DataFrame(rows)
    result.to_csv(args.output, index=False)
    print(result.groupby("quantity")[["ess_bulk", "ess_tail"]].agg(["min", "median"]).to_string())

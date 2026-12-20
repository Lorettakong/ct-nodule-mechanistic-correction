"""Check HMC by integrating y0 analytically and using 2D Gaussian quadrature."""

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr, ndtri, roots_hermitenorm


def reference(obs, nodes, sigma, prior_scale):
    x, weight = roots_hermitenorm(nodes)
    alpha = (0.2 * np.exp(prior_scale * x))[:, None]
    beta = (0.05 * np.exp(prior_scale * x))[None, :]
    e = np.exp(-beta)
    y0_var_given_first = 1 / (4 + 1 / sigma**2)
    y1_mean = e * obs[0] - alpha * np.expm1(-beta) / beta
    y1_var = sigma**2 + e**2 * y0_var_given_first
    innovation = obs[1] - y1_mean
    log_w = (
        np.log(weight[:, None]) + np.log(weight[None, :])
        - 0.5 * (innovation**2 / y1_var + np.log(y1_var))
    )
    w = np.exp(log_w - logsumexp(log_w))
    y0_mean = obs[0] + y0_var_given_first * e / y1_var * innovation
    y0_var = 1 / (1 / y0_var_given_first + e**2 / sigma**2)
    mu = e**2 * y0_mean - alpha * np.expm1(-2 * beta) / beta
    sd = np.sqrt(e**4 * y0_var + sigma**2)
    bounds = []
    for p in (0.025, 0.975):
        endpoints = mu + ndtri(p) * sd
        bounds.append(brentq(lambda q: np.sum(w * ndtr((q - mu) / sd)) - p, endpoints.min(), endpoints.max()))
    return [np.sum(w * mu), *bounds]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--hmc", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sigma", default=0.2, type=float)
    parser.add_argument("--prior-scale", default=0.5, type=float)
    args = parser.parse_args()
    data = pd.read_csv(args.cohort)
    hmc = pd.read_csv(args.hmc).set_index("patient_id", verify_integrity=True)
    results = []
    for pid, group in data.groupby("patient_id"):
        if pid not in hmc.index:
            continue
        group = group.sort_values("t_rel_used")
        if not np.array_equal(group["t_rel_used"], [0, 1, 2]):
            raise ValueError("This benchmark requires times 0, 1, 2")
        obs = np.log(group["V_obs"].to_numpy(float))
        params = (args.sigma, args.prior_scale)
        nodes_low = reference(obs, 90, *params)
        exact = reference(obs, 150, *params)
        rec = hmc.loc[pid]
        hmc_prediction = [rec.gompertz_bayes_pred_y, np.log(rec.gompertz_bayes_interval_low_V), np.log(rec.gompertz_bayes_interval_high_V)]
        results.append([pid, *np.abs(np.subtract(exact, hmc_prediction)), np.max(np.abs(np.subtract(exact, nodes_low)))])
    frame = pd.DataFrame(results, columns=["patient_id", "log_mean_error", "log_lower_error", "log_upper_error", "quadrature_grid_difference"])
    frame.to_csv(args.output, index=False)
    print(frame.drop(columns="patient_id").quantile([0.5, 0.95, 1]).to_string())
    print(frame.nlargest(3, "log_upper_error").to_string(index=False))

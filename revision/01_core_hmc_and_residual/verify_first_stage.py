#!/usr/bin/env python3
"""Check the HMC density and holdout isolation against local NLSTt files."""

import argparse

import numpy as np
import torch
from scipy.special import ndtr
from scipy.stats import norm

import HMC
import nlstt_population_residual_pipeline as pipeline
from run_revised_hmc import observation_quantile


def verify_density():
    for raw_a, raw_b in [(-30, -7), (-1.5, -3), (2.0, 4.0), (21.0, 22.0)]:
        model = HMC.BayesianGompertz().double()
        with torch.no_grad():
            model.raw_alpha.fill_(raw_a)
            model.raw_beta.fill_(raw_b)
        config = HMC.HMCConfig()
        times = torch.tensor([0.0, 1.0])
        observations = torch.tensor([[0.4], [0.7]], dtype=torch.float64)
        _, parts = HMC.total_energy(model, times, observations, 0, config)
        raw = (model.raw_alpha, model.raw_beta)
        alpha, beta = model.alpha, model.beta
        da = torch.autograd.grad(alpha, raw[0], create_graph=True)[0]
        db = torch.autograd.grad(beta, raw[1], create_graph=True)[0]
        ref = -(
            torch.distributions.LogNormal(alpha.new_tensor(config.mu_log_alpha), alpha.new_tensor(config.sd_log_alpha)).log_prob(alpha)
            + torch.distributions.LogNormal(beta.new_tensor(config.mu_log_beta), beta.new_tensor(config.sd_log_beta)).log_prob(beta)
            + torch.log(da * db)
            + torch.distributions.Normal(observations.flatten()[0], config.y0_prior_sd).log_prob(model.y0)
        )
        torch.testing.assert_close(parts["U_prior"], ref)
        actual_gradient = torch.autograd.grad(parts["U_prior"], raw, retain_graph=True)
        ref_gradient = torch.autograd.grad(ref, raw)
        for actual, expected in zip(actual_gradient, ref_gradient):
            torch.testing.assert_close(actual, expected)
    np.testing.assert_allclose(observation_quantile(np.ones(100), 0.2, 0.975), 1 + 0.2 * norm.ppf(0.975))
    latent = np.array([-1.0, 0.0, 3.0])
    for probability in (0.025, 0.975):
        quantile = observation_quantile(latent, 0.2, probability)
        np.testing.assert_allclose(ndtr((quantile - latent) / 0.2).mean(), probability)


def verify_splits(holdout, metadata):
    frame = pipeline.load_frame(holdout, metadata)
    assert len(frame) == 300 and frame.subject_id.nunique() == 263
    groups = frame.subject_id.to_numpy(str)
    folds = pipeline.make_outer_folds_from_groups(groups)
    predictions, quantiles, audit, *_ = pipeline.fit_grouped_predictions(frame)
    assert np.isfinite(predictions).all() and np.isfinite(quantiles).all()
    for fold in np.unique(folds):
        test = folds == fold
        calibration = folds == ((fold + 1) % 5)
        training = ~(test | calibration)
        subject_sets = [set(groups[m]) for m in (training, calibration, test)]
        assert len(set.union(*subject_sets)) == sum(map(len, subject_sets))
    test = folds == 0
    calibration = folds == 1
    for selection in (test, calibration):
        modified = frame.copy()
        modified.loc[selection, "holdout_y_obs"] += 2
        modified.loc[selection, "target_residual_y"] += 2
        modified.loc[selection, "holdout_V_obs"] *= np.exp(2)
        new_pred, new_quantiles, *_ = pipeline.fit_grouped_predictions(modified)
        np.testing.assert_array_equal(predictions[test], new_pred[test])
        if selection is test:
            np.testing.assert_array_equal(quantiles[test], new_quantiles[test])
        else:
            assert not np.array_equal(quantiles[test], new_quantiles[test])
    print("Training/calibration/test subject counts per fold:")
    for split in audit:
        print([split[f"n_{name}_subjects"] for name in ("training", "calibration", "test")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", required=True)
    parser.add_argument("--metadata", required=True)
    args = parser.parse_args()
    verify_density()
    print("Verified transformed density, gradients and predictive quantiles.")
    verify_splits(args.holdout, args.metadata)
    print("Verified group isolation and holdout-outcome perturbation.")

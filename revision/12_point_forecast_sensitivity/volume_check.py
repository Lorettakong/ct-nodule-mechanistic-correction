"""Volume point forecast sensitivity (Supplementary Section S5).

Compares the back-transformed log point forecast with the predictive
arithmetic mean of a future volume observation for Bayesian Gompertz,
Gompertz-based residual correction and GP, using fixed predictions.

Inputs
  --primary       out_of_fold_predictions.csv written by
                  01_core_hmc_and_residual/compare_direct_and_residual.py
  --confirmation  folder written by 06_confirmation_cohort/prepare.py and
                  predict.py (frozen_predictions_local.csv and
                  sealed_test_outcomes.csv)
Output
  volume_choice.csv in this folder (or --output)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(HERE.parent))
import paths  # noqa: E402
SIGMA_D = 0.2


def load(primary, confirmation):
    main = pd.read_csv(primary).query('interval == "raw"')
    confirm = (pd.read_csv(confirmation / 'frozen_predictions_local.csv')
               .query('interval == "raw"')
               .merge(pd.read_csv(confirmation / 'sealed_test_outcomes.csv'), validate='many_to_one')
               .rename(columns={'v2_cm3': 'observed_volume', 'patient_id': 'subject_id'}))
    return [('Main (300)', main), ('Confirmation (501)', confirm)]


def compare(df):
    point = df.pivot(index='trajectory_id', columns='method', values='pred_log')
    raw_g = df[df.method.eq('Gompertz')].set_index('trajectory_id').loc[point.index]
    raw_gp = df[df.method.eq('GP')].set_index('trajectory_id').loc[point.index]
    y = raw_g.observed_volume
    shift = point['Gompertz + residual'] - point.Gompertz
    future_g = raw_g.pred_volume * np.exp(SIGMA_D ** 2 / 2)
    sd_gp = (np.log(raw_gp.interval_high) - np.log(raw_gp.interval_low)) / (2 * norm.ppf(.975))
    assert np.allclose((np.log(raw_gp.interval_high) + np.log(raw_gp.interval_low)) / 2, point.GP)
    alternative = {'Gompertz': future_g,
                   'Gompertz + residual': future_g * np.exp(shift),
                   'GP': np.exp(point.GP + .5 * sd_gp ** 2)}
    for method, forecast in alternative.items():
        yield method, np.mean(np.abs(np.exp(point[method]) - y)), np.mean(np.abs(forecast - y))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--primary', type=Path, default=paths.MATCHED_PREDICTIONS)
    parser.add_argument('--confirmation', type=Path, default=paths.LOCKED)
    parser.add_argument('--output', type=Path, default=paths.OUTPUTS / 'volume_choice.csv')
    args = parser.parse_args()
    rows = [{'cohort': label, 'method': method, 'exp_log_mae': a, 'future_observation_mean_mae': b}
            for label, df in load(args.primary, args.confirmation) for method, a, b in compare(df)]
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(args.output, index=False)


if __name__ == '__main__':
    main()

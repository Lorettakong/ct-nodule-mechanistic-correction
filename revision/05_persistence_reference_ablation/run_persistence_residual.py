"""Persistence + residual ablation on NLSTt-300, matched to work/fair-baselines/run.py."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'mods'))
from nlstt_population_residual_pipeline import (BASE_FEATURES, load_frame, make_outer_folds_from_groups,
    tune_candidate_and_lambda, fit_predict_candidate, conformal_quantile, interval_score)
from compare_grouped_gp import cluster_comparisons

D = HERE / 'data'


def calibrate(lo, hi, y_cal, cal):
    # expansion-only rule, identical to fair-baselines/run.py
    score = np.maximum(lo[cal] - y_cal, y_cal - hi[cal])
    q = max(0, conformal_quantile(score))
    return lo[~cal] - q, hi[~cal] + q, q


frame = load_frame(D / 'holdout_results_all_patients.csv',
                   D / 'nlstt_three_scan_volume_long_with_metadata.csv',
                   D / 'revised_gompertz.csv')
x = frame[BASE_FEATURES[:8]].to_numpy()
obs = frame[['logV0', 'logV1']].to_numpy()
y = frame.holdout_y_obs.to_numpy()
v = frame.holdout_V_obs.to_numpy()
groups = frame.subject_id.to_numpy()
folds = make_outer_folds_from_groups(groups, 5)
base = frame.gompertz_bayes_pred_y.to_numpy()
blo_all = np.log(frame.gompertz_bayes_interval_low_V.to_numpy())
bhi_all = np.log(frame.gompertz_bayes_interval_high_V.to_numpy())

records, audit = [], []
for fold in range(5):
    test = folds == fold
    calibration = folds == (fold + 1) % 5
    fit = ~(test | calibration)
    ev = ~fit
    cal = calibration[ev]
    assert not (set(groups[test]) & set(groups[fit | calibration]))
    assert not (set(groups[calibration]) & set(groups[fit]))
    pers_all = obs[:, 1]
    # Gompertz + residual (reproduction)
    m_g = tune_candidate_and_lambda(x[fit], y[fit] - base[fit], base[fit] - y[fit], groups[fit])
    corr_g = m_g['lambda'] * fit_predict_candidate(m_g['candidate'], x[fit], y[fit] - base[fit], x[ev])[0]
    # Persistence + residual (new): same features, families, grid, grouped inner CV
    m_p = tune_candidate_and_lambda(x[fit], y[fit] - pers_all[fit], pers_all[fit] - y[fit], groups[fit])
    corr_p = m_p['lambda'] * fit_predict_candidate(m_p['candidate'], x[fit], y[fit] - pers_all[fit], x[ev])[0]
    pers = pers_all[ev]
    methods = [
        ('Persistence', pers, pers, pers),
        ('Persistence + residual', pers + corr_p, pers + corr_p, pers + corr_p),
        ('Gompertz', base[ev], blo_all[ev], bhi_all[ev]),
        ('Gompertz + residual', base[ev] + corr_g, blo_all[ev] + corr_g, bhi_all[ev] + corr_g),
    ]
    for name, point, lo, hi in methods:
        l, h, q = calibrate(lo, hi, y[calibration], cal)
        l, h = np.exp(l), np.exp(h)
        p = point[~cal]
        records.append(pd.DataFrame({'fold': fold, 'trajectory_id': frame.patient_id[test], 'subject_id': groups[test],
            'method': name, 'interval': 'calibrated', 'pred_log': p, 'sq_log': (p - y[test]) ** 2,
            'abs_vol': np.abs(np.exp(p) - v[test]), 'covered': (l <= v[test]) & (v[test] <= h), 'width': h - l,
            'score': [interval_score(o, a, b) for o, a, b in zip(v[test], l, h)], 'lower': l, 'upper': h}))
        audit.append({'fold': fold, 'method': name, 'log_quantile': q})
    audit.append({'fold': fold, 'method': 'selection', 'gompertz_resid': f"{m_g['candidate'].name} lam={m_g['lambda']:.2f}",
                  'persistence_resid': f"{m_p['candidate'].name} lam={m_p['lambda']:.2f}"})

pred = pd.concat(records, ignore_index=True)

# Reproduction check against the stored fair-baseline predictions (expansion-only)
old = pd.read_csv(D / 'predictions_local.csv').query("interval=='expansion_only'")
for name in ['Persistence', 'Gompertz', 'Gompertz + residual']:
    a = pred[pred.method == name].set_index('trajectory_id').sort_index()
    b = old[old.method == name].set_index('trajectory_id').sort_index()
    assert len(a) == len(b) == 300
    for c in ['pred_log', 'lower', 'upper', 'score']:
        assert np.allclose(a[c], b[c], rtol=1e-9, atol=1e-11), (name, c)
print('Reproduced stored predictions for Persistence, Gompertz, Gompertz + residual: OK')

cols = ['sq_log', 'abs_vol', 'covered', 'width', 'score']
rep = pred.groupby('method')[cols].mean()
rep.sq_log = np.sqrt(rep.sq_log)
rep = rep.rename(columns={'sq_log': 'log_rmse', 'abs_vol': 'mae_cm3', 'covered': 'coverage'})
print(rep.round(4).to_string())
pc = cluster_comparisons(pred, baselines=('Persistence + residual', 'Persistence', 'Gompertz'))
print(pc.round(4).to_string(index=False))
print(pd.DataFrame(audit).to_string(index=False))
out = HERE / 'results'
out.mkdir(exist_ok=True)
rep.to_csv(out / 'metrics.csv'); pc.to_csv(out / 'paired.csv', index=False); pred.to_csv(out / 'predictions.csv', index=False)
pd.DataFrame(audit).to_csv(out / 'audit.csv', index=False)

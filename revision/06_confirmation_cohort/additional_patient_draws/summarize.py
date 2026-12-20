from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd

root=Path(__file__).parent
agg=root/'aggregate'
metrics=pd.read_csv(agg/'metrics.csv')
trial=pd.read_csv(root/'exploratory_joint_loss.csv')
parts=pd.read_csv(agg/'split_audit.csv')
assert metrics.seed.nunique()==5 and metrics.groupby('seed').size().eq(7).all()
assert trial.seed.nunique()==5 and trial.groupby('seed').size().eq(2).all()
assert parts.test_trajectories.ge(500).all()
indexed=metrics.set_index(['method','seed'])
main=indexed.loc['Gompertz + residual'].sort_index()
gp=indexed.loc['GP'].sort_index()
delta=main-gp
vs=delta[['log_rmse','abs_vol','covered','score']].copy()
vs.covered*=100
vs.columns=['delta_log_rmse','delta_volume_mae_cm3','delta_coverage_pp','delta_interval_score_cm3']
vs.to_csv(agg/'new_method_minus_gp.csv')
assert np.allclose(trial.query('method=="original"').sort_values('seed').log_rmse,main.log_rmse)
assert np.allclose(trial.query('method=="original"').sort_values('seed').mae_cm3,main.abs_vol)
trial_delta=trial.query("method=='joint_loss_shrinkage'").set_index('seed').drop(columns='method')-trial.query("method=='original'").set_index('seed').drop(columns='method')
trial_delta.to_csv(agg/'joint_loss_minus_original.csv')
print('Coverage new range',main.covered.min(),main.covered.max())
print('GP comparison'); print(vs.to_string(float_format=lambda v:f'{v:+.5f}'))
print('Winning model in each draw');print(pd.read_csv(agg/'metric_winners.csv').to_string(index=False))
print('Exploratory differences'); print(trial_delta.to_string(float_format=lambda v:f'{v:+.5f}'))
print('Mean exploratory difference',trial_delta.mean().to_dict())
with ZipFile(root.parents[2]/'outputs/BSPC_patient_sampling_sensitivity.zip','w',ZIP_DEFLATED) as z:
 for name in ('protocol.txt','run.py','explore_loss.py','summarize.py','exploratory_joint_loss.csv'):
  z.write(root/name,name)
 for path in sorted(agg.glob('*.csv')):
  z.write(path,'aggregate/'+path.name)
 z.writestr('README.txt','Five fixed alternative patient draws from the same previously MAP-evaluated source. Coverage gaps are relative to nominal 95%; delta_coverage_pp is in percentage points. Each run uses the same seven comparators. The joint-loss shrinkage change is a separate exploratory comparison and uses only fitting folds to select the shrinkage. Only aggregate outputs are included. Manuscript unchanged.\n')

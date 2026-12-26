from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
import paths  # noqa: E402
locked = paths.LOCKED
sys.path.insert(0, str(paths.CORE))
from compare_direct_and_residual import fit_direct
from compare_grouped_gp import cluster_comparisons
from nlstt_population_residual_pipeline import conformal_quantile, interval_score

def read(name):
    return pd.read_csv(locked / name, dtype={'patient_id': str, 'trajectory_id': str})

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

freeze = json.loads((locked/'freeze_hashes.json').read_text())
assert digest(locked/'membership_local.csv') == freeze['membership_local.csv']
assert digest(locked/'frozen_predictions_local.csv') == (locked/'prediction_sha256.txt').read_text().strip()
keys = ['trajectory_id','patient_id','role']
manifest = read('membership_local.csv')
f = read('features.csv')
pd.testing.assert_frame_equal(f[keys].sort_values(keys).reset_index(drop=True), manifest[keys].sort_values(keys).reset_index(drop=True))
assert f.trajectory_id.is_unique and f.groupby('patient_id').role.nunique().eq(1).all()
assert f.groupby('role').size().to_dict() == {'fit':303,'cal':177,'test':501}
assert f.groupby('role').patient_id.nunique().to_dict() == {'fit':176,'cal':96,'test':305}
fit = f.role.eq('fit'); cal = f.role.eq('cal'); test = f.role.eq('test')
v0, v1 = f.v0_cm3, f.v1_cm3
delta = np.log(v1)-np.log(v0)
x = np.column_stack([np.log(v0),np.log(v1),delta,abs(delta),v1/v0,v0,v1,(v0+v1)/2])
train_cal = read('fit_cal_outcomes.csv').set_index('trajectory_id', verify_integrity=True)
assert set(train_cal.index)==set(f.loc[~test,'trajectory_id'])
log_y = np.log(f.trajectory_id.map(train_cal.v2_cm3))
direct, model, shrink = fit_direct(x[fit],log_y[fit].to_numpy(),f.loc[fit,'patient_id'].to_numpy(),x[~fit])
rows=[]
for name, pt in [('Direct CT regression',direct),('Persistence',np.log(v1[~fit]).to_numpy())]:
    cal_rows = cal[~fit].to_numpy()
    errs = np.abs(log_y[cal].to_numpy()-pt[cal_rows])
    q = conformal_quantile(errs)
    assert q==np.sort(errs)[169]
    p=pt[~cal_rows]
    rows.append(f.loc[test,['trajectory_id','patient_id']].assign(method=name,interval='calibrated',pred_log=p,interval_low=np.exp(p-q),interval_high=np.exp(p+q)))
    print(name,'q=',q)
new=pd.concat(rows,ignore_index=True)
new.to_csv(here/'new_predictions.csv',index=False)
print('Direct CT selected:',model,shrink)
old=read('frozen_predictions_local.csv').query("interval=='calibrated'")
pred=pd.concat([old,new],ignore_index=True)
pred['pred_volume']=np.exp(pred.pred_log)
obs=read('sealed_test_outcomes.csv').set_index('trajectory_id',verify_integrity=True)
assert set(obs.index)==set(f.loc[test,'trajectory_id'])
for _,part in pred.groupby('method'):
    assert len(part)==501 and part.trajectory_id.is_unique
    assert set(zip(part.trajectory_id,part.patient_id))==set(zip(f.loc[test,'trajectory_id'],f.loc[test,'patient_id']))
y=pred.trajectory_id.map(obs.v2_cm3)
pred['sq_log']=(pred.pred_log-np.log(y))**2
pred['abs_vol']=abs(pred.pred_volume-y)
pred['covered']=y.between(pred.interval_low,pred.interval_high)
pred['width']=pred.interval_high-pred.interval_low
pred['score']=[interval_score(a,b,c) for a,b,c in zip(y,pred.interval_low,pred.interval_high)]
pred=pred.rename(columns={'patient_id':'subject_id'})
res=pred.groupby('method')[['sq_log','abs_vol','covered','width','score']].mean().rename(columns={'sq_log':'log_rmse','abs_vol':'mae_cm3'})
res.log_rmse=np.sqrt(res.log_rmse)
gold=pd.read_csv(paths.CONFIRMATION/'unified_test_metrics.csv').query("interval=='calibrated'").set_index('method')
np.testing.assert_allclose(res.loc[gold.index], gold[res.columns],rtol=1e-10)
res['covered_n']=pred.groupby('method').covered.sum()
paired=cluster_comparisons(pred,seed=20261217,draws=5000,baselines=('GP','Gompertz','Direct CT regression','Persistence'))
old_pairs=pd.read_csv(paths.CONFIRMATION/'unified_paired_patient_bootstrap.csv').set_index(['baseline','metric'])
np.testing.assert_allclose(paired.set_index(['baseline','metric']).loc[old_pairs.index],old_pairs,atol=1e-12)
res.to_csv(here/'comparison.csv');paired.to_csv(here/'paired.csv',index=False)
print(res.to_string());print(paired.tail(10).to_string(index=False))

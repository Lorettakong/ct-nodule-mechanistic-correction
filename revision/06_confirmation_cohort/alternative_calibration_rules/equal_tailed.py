"""Exploratory comparison of equal-tailed and joint signed split conformal."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parents[1]))
import paths
sys.path.insert(0,str(paths.CORE))
from audit_development import POOL, perform_audit
from predict import grid_checked, tune_candidate_and_lambda, fit_predict_candidate, conformal_quantile, select_gp, gp_fit_predict
from nlstt_population_residual_pipeline import make_outer_folds_from_groups, interval_score
run_source=(HERE.parent/'additional_patient_draws/run.py').read_text()
a=run_source.index('def allocate(')
b=run_source.index('\ndef fit_predict(',a)
exec(compile(run_source[a:b],str(HERE/'run.py'),'exec'))
SEEDS=(20261217,)
groups,_,suspect=perform_audit()
assert not suspect
excluded=set.union(*groups.values())
pool=pd.read_csv(POOL,dtype={'patient_id':str,'trajectory_id':str})
labels=pool.loc[~pool.patient_id.isin(excluded)].set_index('trajectory_id')
features=labels.reset_index()[['trajectory_id','patient_id','v0_cm3','v1_cm3']]
cache={}
rows=[]
for seed in SEEDS:
    d=allocate(features,seed)
    locked=pd.read_csv(HERE.parent/'locked/membership_local.csv',dtype=str)
    assert set(d[['trajectory_id','patient_id','role']].itertuples(index=False,name=None))==set(locked[['trajectory_id','patient_id','role']].itertuples(index=False,name=None))
    for i,v0,v1 in d[~d.trajectory_id.isin(cache)][['trajectory_id','v0_cm3','v1_cm3']].itertuples(index=False,name=None):
        cache[i]=grid_checked(np.log([v0,v1]))[0]
    ref,_,lo,hi=np.stack([cache[i] for i in d.trajectory_id]).T
    v0,v1=d[['v0_cm3','v1_cm3']].to_numpy().T
    log0,log1=np.log(v0),np.log(v1)
    growth=log1-log0
    x=np.column_stack((log0,log1,growth,abs(growth),v1/v0,v0,v1,(v0+v1)/2))
    fit=d.role.eq('fit').to_numpy()
    cal=d.role.eq('cal').to_numpy()
    test=d.role.eq('test').to_numpy()
    assert len(set(d[fit].patient_id)&set(d[test].patient_id))==0
    fit_y=np.log(labels.loc[d[fit].trajectory_id,'v2_cm3'].to_numpy())
    cal_y=np.log(labels.loc[d[cal].trajectory_id,'v2_cm3'].to_numpy())
    subject=d[fit].patient_id.to_numpy()
    best=tune_candidate_and_lambda(x[fit],fit_y-ref[fit],ref[fit]-fit_y,subject)
    cand=best['candidate']
    pred=best['lambda']*fit_predict_candidate(cand,x[fit],fit_y-ref[fit],x[~fit])[0]
    ev=~fit
    is_cal=cal[ev]
    length,noise=select_gp(x[fit],fit_y,subject)
    gp,gplo,gphi=gp_fit_predict(x[fit],fit_y,x[ev],length,noise)
    for method,point,lower,upper in [('Gompertz + residual',ref[ev]+pred,lo[ev]+pred,hi[ev]+pred),
                                       ('GP',gp,gplo,gphi)]:
        central=conformal_quantile(np.maximum(lower[is_cal]-cal_y,cal_y-upper[is_cal]))
        left=conformal_quantile(lower[is_cal]-cal_y,alpha=.025)
        right=conformal_quantile(cal_y-upper[is_cal],alpha=.025)
        y=labels.loc[d[test].trajectory_id,'v2_cm3'].to_numpy()
        for scheme, qlo, qhi in [('expansion_only',max(central,0),max(central,0)),
                                ('signed',central,central),('equal_tailed',left,right)]:
            llog=lower[~is_cal]-qlo
            hlog=upper[~is_cal]+qhi
            crossed=llog>hlog
            mid=(llog+hlog)/2
            l=np.exp(np.where(crossed,mid,llog))
            h=np.exp(np.where(crossed,mid,hlog))
            cover=np.mean((l<=y)&(y<=h))
            rows.append({'seed':seed,'method':method,'scheme':scheme,'lower_adjustment':qlo,
                         'upper_adjustment':qhi,'projected':int(crossed.sum()),
                         'covered_count':int(np.sum((l<=y)&(y<=h))),
                         'coverage':cover,'width_cm3':np.mean(h-l),
                         'interval_score_cm3':np.mean([interval_score(v,a,b) for v,a,b in zip(y,l,h)])})
    print(pd.DataFrame(rows).to_string(index=False),flush=True)
    pd.DataFrame(rows).to_csv(HERE/'equal_tailed_calibration.csv',index=False)

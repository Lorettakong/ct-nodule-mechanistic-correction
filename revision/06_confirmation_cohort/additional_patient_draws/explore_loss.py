"""One exploratory change: include volume MAE in fitting-only shrinkage selection."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from audit_development import POOL, perform_audit
from predict import grid_checked, tune_candidate_and_lambda, fit_predict_candidate, conformal_quantile
from nlstt_population_residual_pipeline import make_outer_folds_from_groups, interval_score
run_source=(HERE/'run.py').read_text()
a=run_source.index('def allocate(')
b=run_source.index('\ndef fit_predict(',a)
exec(compile(run_source[a:b],str(HERE/'run.py'),'exec'))
SEEDS=(20261219,20261220,20261221,20261222,20261223)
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
    inner=make_outer_folds_from_groups(subject,4)
    oof=np.empty(len(fit_y))
    for k in range(4):
        tr=inner!=k
        oof[~tr]=fit_predict_candidate(cand,x[fit][tr],(fit_y-ref[fit])[tr],x[fit][~tr])[0]
    lam=np.linspace(0,1.5,31)
    forecasts=ref[fit,None]+oof[:,None]*lam
    logmse=((forecasts-fit_y[:,None])**2).mean(axis=0)
    volmae=np.abs(np.exp(forecasts)-np.exp(fit_y[:,None])).mean(axis=0)
    # Hold the selected learner family fixed; use a 50:50 average of losses
    # normalized to the zero-correction comparator within the fitting data.
    picked=lam[np.argmin(.5*logmse/logmse[0]+.5*volmae/volmae[0])]
    pred=fit_predict_candidate(cand,x[fit],fit_y-ref[fit],x[~fit])[0]
    is_cal=cal[~fit]
    for method,strength in [('original',best['lambda']),('joint_loss_shrinkage',picked)]:
        corr=strength*pred
        q=conformal_quantile(np.maximum.reduce([lo[cal]+corr[is_cal]-cal_y,
                                               cal_y-hi[cal]-corr[is_cal], np.zeros(len(cal_y))]))
        l,h=np.exp(lo[test]+corr[~is_cal]-q),np.exp(hi[test]+corr[~is_cal]+q)
        pt=ref[test]+corr[~is_cal]
        y=labels.loc[d[test].trajectory_id,'v2_cm3'].to_numpy()
        cover=np.mean((l<=y)&(y<=h))
        rows.append({'seed':seed,'method':method,'lambda':strength,
                     'log_rmse':np.sqrt(np.mean((pt-np.log(y))**2)), 'mae_cm3':np.mean(abs(np.exp(pt)-y)),
                     'coverage':cover,'coverage_gap':abs(cover-.95), 'width_cm3':np.mean(h-l),
                     'interval_score_cm3':np.mean([interval_score(v,a,b) for v,a,b in zip(y,l,h)])})
    print(rows[-2:],flush=True)
    pd.DataFrame(rows).to_csv(HERE/'exploratory_joint_loss.csv',index=False)

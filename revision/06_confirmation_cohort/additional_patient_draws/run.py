from pathlib import Path
import importlib.util
import itertools
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parents[1]))
import paths
sys.path.insert(0,str(paths.CORE))
from audit_development import POOL, perform_audit
from predict import (grid_checked, select_gp, gp_fit_predict, tune_candidate_and_lambda,
                     fit_predict_candidate, conformal_quantile)
from compare_direct_and_residual import fit_direct
from nlstt_population_residual_pipeline import interval_score
from compare_grouped_gp import cluster_comparisons
spec=importlib.util.spec_from_file_location('fair_baselines',paths.PRIMARY_BENCHMARK_SCRIPT)
fair=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fair)
SEEDS=(20261219,20261220,20261221,20261222,20261223)
R=HERE/'aggregate'
R.mkdir(exist_ok=False)

def allocate(pool,seed):
    subjects=pool.groupby('patient_id').size()
    patient_order=iter(np.random.default_rng(seed).permutation(np.array(sorted(subjects.index))))
    roles={}
    for role,limit in [('fit',300),('cal',175),('test',500)]:
        n=0
        while n<limit:
            pid=next(patient_order)
            roles[pid]=role
            n+=subjects[pid]
    return pool[pool.patient_id.isin(roles)].assign(role=lambda d:d.patient_id.map(roles))

def fit_predict(split, fit_y, cal_y, references):
    obs=split[['v0_cm3','v1_cm3']].to_numpy()
    logobs=np.log(obs)
    v0,v1=obs.T
    log0,log1=logobs.T
    g=log1-log0
    x=np.column_stack([log0,log1,g,np.abs(g),v1/v0,v0,v1,(v0+v1)/2])
    fit=split.role.eq('fit').to_numpy()
    ev=~fit
    cal=split.role.to_numpy()[ev]=='cal'
    sub=split.patient_id.to_numpy()[fit]
    ref,_,rawlo,rawhi=references.T
    length,noise=select_gp(x[fit],fit_y,sub)
    gp,gplo,gphi=gp_fit_predict(x[fit],fit_y,x[ev],length,noise)
    yres=fit_y-ref[fit]
    reg=tune_candidate_and_lambda(x[fit],yres,-yres,sub)
    correction=reg['lambda']*fit_predict_candidate(reg['candidate'],x[fit],yres,x[ev])[0]
    direct,_,_=fit_direct(x[fit],fit_y,sub,x[ev])
    damped_gamma=fair.select_damping(logobs[fit],fit_y,sub)
    persistence=log1[ev]
    damped=persistence+damped_gamma*g[ev]
    train=np.column_stack((logobs[fit],fit_y))
    prior=fair.fit_population_prior(train,sub,72)
    for n in (96,128,160,200):
        nxt=fair.fit_population_prior(train,sub,n)
        discrepancy=max(np.abs(nxt-prior))
        prior=nxt
        if discrepancy<=.005: break
    else: raise RuntimeError('Prior-grid check failed')
    pop,poplo,pophi=np.stack([fair.stable_pop_predict(row,prior)[0] for row in logobs[ev]]).T
    methods=[('Persistence',persistence,persistence,persistence),
             ('Damped log-linear',damped,damped,damped),
             ('Direct CT regression',direct,direct,direct),('GP',gp,gplo,gphi),
             ('Gompertz',ref[ev],rawlo[ev],rawhi[ev]),
             ('Population-prior Gompertz',pop,poplo,pophi),
             ('Gompertz + residual',ref[ev]+correction,rawlo[ev]+correction,rawhi[ev]+correction)]
    keys=split[split.role.eq('test')][['trajectory_id','patient_id']]
    output=[]
    for method,y,lo,hi in methods:
        q=conformal_quantile(np.maximum.reduce([lo[cal]-cal_y,cal_y-hi[cal],np.zeros(len(cal_y))]))
        output.append(keys.assign(method=method,interval='calibrated',point=y[~cal],lower=np.exp(lo[~cal]-q),upper=np.exp(hi[~cal]+q)))
    return pd.concat(output),reg['candidate'].name,reg['lambda']

groups,_,suspect=perform_audit()
assert not suspect
excluded=set.union(*groups.values())
pool=pd.read_csv(POOL,dtype={'patient_id':str,'trajectory_id':str})
eligible=pool.loc[~pool.patient_id.isin(excluded)]
features=eligible[['trajectory_id','patient_id','v0_cm3','v1_cm3']]
assignments={seed:allocate(features,seed) for seed in SEEDS}
fits,metrics,comparisons,summary=[],[],[],[]
cache={}
labels=eligible.set_index('trajectory_id')
for seed,split in assignments.items():
    assert set(split.patient_id).isdisjoint(excluded)
    members=[set(g.patient_id) for _,g in split.groupby('role')]
    assert all(x.isdisjoint(y) for x,y in itertools.combinations(members,2))
    missing=split[~split.trajectory_id.isin(cache)]
    for t,v0,v1 in missing[['trajectory_id','v0_cm3','v1_cm3']].itertuples(index=False,name=None):
        cache[t]=grid_checked(np.log([v0,v1]))[0]
    references=np.stack([cache[t] for t in split.trajectory_id])
    partition=lambda r:split.loc[split.role.eq(r),'trajectory_id']
    fit_y=np.log(labels.loc[partition('fit'),'v2_cm3'].to_numpy())
    cal_y=np.log(labels.loc[partition('cal'),'v2_cm3'].to_numpy())
    predictions,name,lam=fit_predict(split,fit_y,cal_y,references)
    truth=labels.loc[partition('test'),['v2_cm3','growth_class']]
    assert not truth.growth_class.eq('rapid_growth').any()
    p=predictions.merge(truth,left_on='trajectory_id',right_index=True,validate='many_to_one').rename(columns={'patient_id':'subject_id'})
    v=p.v2_cm3
    p['sq_log']=(p.point-np.log(v))**2
    p['abs_vol']=(np.exp(p.point)-v).abs()
    p['covered']=v.between(p.lower,p.upper)
    p['width']=p.upper-p.lower
    p['score']=[interval_score(o,a,b) for o,a,b in zip(v,p.lower,p.upper)]
    baselines=tuple(sorted(set(p.method)-{'Gompertz + residual'}))
    contrast=cluster_comparisons(p,seed=seed,baselines=baselines).assign(seed=seed)
    comparisons.append(contrast)
    tab=p.groupby('method')[['sq_log','abs_vol','covered','width','score']].mean()
    tab['log_rmse']=np.sqrt(tab.pop('sq_log'))
    tab['coverage_gap']=(tab.covered-.95).abs()
    metrics.append(tab.assign(seed=seed))
    counts=split.groupby('role').agg(trajectories=('trajectory_id','size'),patients=('patient_id','nunique'))
    fits.append({'seed':seed,'residual_model':name,'lambda':lam,**{f'{role}_{unit}':counts.loc[role,unit] for role in counts.index for unit in counts.columns}})
    summary.append({'seed':seed,**{'best_'+metric:'; '.join(tab.index[np.isclose(tab[metric],tab[metric].min(),atol=1e-12,rtol=0)]) for metric in ['log_rmse','abs_vol','coverage_gap','score','width']}})
    print(seed,tab.round(5).to_string(),flush=True)
    pd.concat(metrics).to_csv(R/'metrics.csv')
    pd.concat(comparisons,ignore_index=True).to_csv(R/'paired_patient_bootstrap.csv',index=False)
    pd.DataFrame(fits).to_csv(R/'split_audit.csv',index=False)
    pd.DataFrame(summary).to_csv(R/'metric_winners.csv',index=False)

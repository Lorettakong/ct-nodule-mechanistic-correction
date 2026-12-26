"""Predict from locked partitions. This script never opens the test outcome file."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr, ndtri, roots_hermitenorm

ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent))
import paths
RUN=paths.LOCKED
sys.path.insert(0,str(paths.CORE))
from compare_grouped_gp import select_gp, gp_fit_predict
from nlstt_population_residual_pipeline import tune_candidate_and_lambda, fit_predict_candidate, conformal_quantile, BASE_FEATURES
from run_multichain_gompertz import sample, split_rhat
from run_revised_hmc import observation_quantile
from check_gompertz_quadrature import reference

SIGMA=.2
PRIOR=.5
TARGETS=['log_mean','log_mean_volume','log_lower','log_upper']

@lru_cache(maxsize=None)
def grid(n):
    x, w=roots_hermitenorm(n)
    alpha=(.2*np.exp(PRIOR*x))[:,None]
    beta=(.05*np.exp(PRIOR*x))[None,:]
    e=np.exp(-beta)
    y0v1=1/(4+1/SIGMA**2)
    v1=SIGMA**2+e**2*y0v1
    y0v2=1/(1/y0v1+e**2/SIGMA**2)
    latent_var=e**4*y0v2
    with np.errstate(divide='ignore'):
        logw=np.log(w)
    return e, y0v1, v1, latent_var, -alpha*np.expm1(-beta)/beta, -alpha*np.expm1(-2*beta)/beta, logw[:,None]+logw[None,:]

def quadrature(obs, n):
    e, y0v1, v1, latent_var, increment1, increment2, logw=grid(n)
    innov=obs[1]-e*obs[0]-increment1
    logpost=logw-.5*(innov**2/v1+np.log(v1))
    logpost-=logsumexp(logpost)
    w=np.exp(logpost)
    mu=e**2*(obs[0]+y0v1*e/v1*innov)+increment2
    sd=np.sqrt(latent_var+SIGMA**2)
    endpoints=[]
    for p in [.025,.975]:
        q=mu+ndtri(p)*sd
        endpoints.append(brentq(lambda u:np.sum(w*ndtr((u-mu)/sd))-p,q.min(),q.max()))
    return np.array([np.sum(w*mu),logsumexp(logpost+mu+.5*latent_var),*endpoints])

def grid_checked(obs):
    for n1,n2 in [(90,150),(240,320),(400,480)]:
        a,b=quadrature(obs,n1),quadrature(obs,n2)
        err=np.abs(a-b)
        if np.max(err)<=1e-5:
            return b,err,n2
    raise RuntimeError('A trajectory did not pass the locked quadrature tolerance')

def hmc_check(frame, warmup, draws):
    obs=frame[['logV0','logV1']].to_numpy()
    args=SimpleNamespace(sigma=SIGMA,prior_scale=PRIOR,step=.125,seed=20261218,warmup=warmup,draws=draws)
    z, accept=sample(np.ones(len(obs)),obs,args)
    alpha=.2*np.exp(PRIOR*z[...,0])
    beta=.05*np.exp(PRIOR*z[...,1])
    y0=obs[:,0,None,None]+.5*z[...,2]
    latent=y0*np.exp(-2*beta)-alpha*np.expm1(-2*beta)/beta
    flat=latent.reshape(len(obs),-1)
    results=np.array([[d.mean(),logsumexp(d)-np.log(len(d)),
                        observation_quantile(d,SIGMA,.025),observation_quantile(d,SIGMA,.975)] for d in flat])
    error=np.abs(results-frame[TARGETS].to_numpy())
    rhats=np.array([max(split_rhat(chains[i]) for chains in [alpha,beta,y0,latent]) for i in range(len(obs))])
    summary=pd.DataFrame(error,columns=TARGETS).quantile([.5,.95,1])
    passed=bool((summary.loc[.95]<=.03).all() and (summary.loc[1]<=.075).all() and rhats.max()<=1.01)
    report={'warmup':warmup,'draws_per_chain':draws,'sample':len(obs),'max_rhat':float(rhats.max()),
            'minimum_acceptance':float(accept.min()),'passed':passed,'absolute_errors':summary.to_dict()}
    return report

def run():
    frame=pd.read_csv(RUN/'features.csv',dtype={'trajectory_id':str,'patient_id':str})
    v0,v1=frame.v0_cm3,frame.v1_cm3
    frame['logV0'],frame['logV1']=np.log(v0),np.log(v1)
    frame['train_log_growth']=frame.logV1-frame.logV0
    frame['train_abs_log_growth']=frame.train_log_growth.abs()
    frame['train_volume_ratio']=v1/v0
    frame['baseline_volume'],frame['followup_volume'],frame['mean_train_volume']=v0,v1,(v0+v1)/2
    obs=frame[['logV0','logV1']].to_numpy()
    expected=reference(obs[0],150,SIGMA,PRIOR)
    assert np.allclose(quadrature(obs[0],150)[[0,2,3]],expected,atol=1e-10)
    q=np.array([np.r_[stats,err,n] for stats,err,n in map(grid_checked,obs)])
    frame[TARGETS]=q[:,:4]
    report={'grid_max_abs_error':dict(zip(TARGETS,q[:,4:8].max(axis=0).tolist())),
            'grid_counts':{str(int(n)):int(sum(q[:,8]==n)) for n in np.unique(q[:,8])}}
    print(json.dumps(report),flush=True)
    subset=frame.set_index('trajectory_id').loc[pd.read_csv(RUN/'hmc_check_membership.csv').trajectory_id]
    report['hmc']=[hmc_check(subset,500,1500)]
    if not report['hmc'][0]['passed']:
        report['hmc'].append(hmc_check(subset,1000,6000))
    (RUN/'numerical_qc.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['hmc']),flush=True)
    if not report['hmc'][-1]['passed']:
        raise RuntimeError('The preregistered HMC agreement check did not pass')

    fit=frame[frame.role.eq('fit')].merge(pd.read_csv(RUN/'fit_cal_outcomes.csv'),validate='one_to_one')
    ev=frame[~frame.role.eq('fit')].reset_index(drop=True)
    cal=ev[ev.role.eq('cal')][['trajectory_id']].merge(pd.read_csv(RUN/'fit_cal_outcomes.csv'),validate='one_to_one')
    cal_y=np.log(cal.v2_cm3.to_numpy())
    assert cal.trajectory_id.tolist()==ev[ev.role.eq('cal')].trajectory_id.tolist()
    train_y=np.log(fit.v2_cm3.to_numpy())
    features=BASE_FEATURES[:8]
    x,z=fit[features].to_numpy(),ev[features].to_numpy()
    subjects=fit.patient_id.to_numpy()
    length,noise=select_gp(x,train_y,subjects)
    gp_log,gp_lo,gp_hi=gp_fit_predict(x,train_y,z,length,noise)
    error=train_y-fit.log_mean.to_numpy()
    best=tune_candidate_and_lambda(x,error,-error,subjects)
    corr=best['lambda']*fit_predict_candidate(best['candidate'],x,error,z)[0]
    ref=ev.log_mean.to_numpy()
    lo,hi=ev.log_lower.to_numpy(),ev.log_upper.to_numpy()
    is_cal=ev.role.eq('cal').to_numpy()
    methods=[('GP',gp_log,np.exp(gp_log),gp_lo,gp_hi),
             ('Gompertz',ref,np.exp(ev.log_mean_volume.to_numpy()),lo,hi),
             ('Gompertz + residual',ref+corr,np.exp(ref+corr),lo+corr,hi+corr)]
    fit_report={'gp_length':length,'gp_noise':noise,'residual_model':best['candidate'].name,
                'residual_lambda':float(best['lambda']),'expansions':{}}
    predictions=[]
    test=~is_cal
    for name,point,volume,lower,upper in methods:
        scores=np.maximum.reduce([lower[is_cal]-cal_y,cal_y-upper[is_cal],np.zeros(is_cal.sum())])
        expansion=conformal_quantile(scores)
        fit_report['expansions'][name]=float(expansion)
        for label,add in [('raw',0),('calibrated',expansion)]:
            predictions.append(ev.loc[test,['trajectory_id','patient_id']].assign(
                method=name,interval=label,pred_log=point[test],pred_volume=volume[test],
                interval_low=np.exp(lower[test]-add),interval_high=np.exp(upper[test]+add)))
    pd.concat(predictions).to_csv(RUN/'frozen_predictions_local.csv',index=False,mode='x')
    (RUN/'fit_audit.json').write_text(json.dumps(fit_report,indent=2))
    print(json.dumps(fit_report))

if __name__=='__main__':
    run()

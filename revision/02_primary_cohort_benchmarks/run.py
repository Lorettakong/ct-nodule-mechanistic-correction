"""Matched NLSTt-300 baselines and signed conformal sensitivity."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import logsumexp, ndtr, ndtri, roots_hermitenorm

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
sys.path.insert(0,str(WORK/'bspc-revision'))
from nlstt_population_residual_pipeline import (BASE_FEATURES, load_frame, make_outer_folds_from_groups,
    tune_candidate_and_lambda, fit_predict_candidate, conformal_quantile, interval_score)
from compare_grouped_gp import select_gp, gp_fit_predict, cluster_comparisons
from compare_direct_and_residual import fit_direct
REPO=Path('/Users/zhiqiangkong/Documents/New project/bayesian-pinn-lung-tumor-growth')
SIGMA=.2
INITIAL=np.log([.2,.05])
PRIOR_SD=.5
Y0_VAR=1/(4+1/SIGMA**2)

@lru_cache(maxsize=None)
def nodes(n):
    x,w=roots_hermitenorm(n)
    with np.errstate(divide='ignore'):
        logw=np.log(w)-.5*np.log(2*np.pi)
    return x,logw[:,None]+logw[None,:]

def kinetics(prior,n):
    z, logw=nodes(n)
    alpha=np.exp(prior[0]+PRIOR_SD*z)[:,None]
    beta=np.exp(prior[1]+PRIOR_SD*z)[None,:]
    e=np.exp(-beta)
    b1=-alpha*np.expm1(-beta)/beta
    b2=-alpha*np.expm1(-2*beta)/beta
    return e,b1,b2,logw

def fit_population_prior(obs, subjects, n=32):
    # Marginal likelihood of years 1 and 2 conditional on the first scan,
    # integrating the observation-centered y0 and both kinetic parameters.
    subject_weights=1/pd.Series(subjects).map(pd.Series(subjects).value_counts()).to_numpy()
    y0,y1,y2=obs.T[:,:,None,None]
    def objective(prior):
        e,b1,b2,logw=kinetics(prior,n)
        v1=SIGMA**2+Y0_VAR*e**2
        v2=SIGMA**2+Y0_VAR*e**4
        cov=Y0_VAR*e**3
        determinant=v1*v2-cov**2
        r1=y1-y0*e-b1
        r2=y2-y0*e**2-b2
        logp=logsumexp(logw-.5*(np.log(determinant)+(v2*r1**2-2*cov*r1*r2+v1*r2**2)/determinant),
                       axis=(1,2))
        # Unit-SD Gaussian regularization on each fitted log-prior center.
        return -float(subject_weights@logp)+.5*np.sum((prior-INITIAL)**2)
    bounds=list(zip(INITIAL-2,INITIAL+2))
    opt=minimize(objective,INITIAL,method='L-BFGS-B',bounds=bounds)
    if not opt.success:
        raise RuntimeError(f'Population prior optimization: {opt.message}')
    return opt.x

def pop_predict(obs, prior, n):
    e,b1,b2,logw=kinetics(prior,n)
    v1=SIGMA**2+Y0_VAR*e**2
    innov=obs[1]-obs[0]*e-b1
    logpost=logw-.5*(np.log(v1)+innov**2/v1)
    w=np.exp(logpost-logsumexp(logpost))
    y0mean=obs[0]+Y0_VAR*e/v1*innov
    latent=e**2*y0mean+b2
    sd=np.sqrt(SIGMA**2+e**4/(1/Y0_VAR+e**2/SIGMA**2))
    probs=(.025,.975)
    output=[np.sum(w*latent)]
    for p in probs:
        q=latent+ndtri(p)*sd
        output.append(brentq(lambda u:np.sum(w*ndtr((u-latent)/sd))-p,q.min(),q.max()))
    return np.array(output)

def stable_pop_predict(obs,prior):
    for low,high in [(90,150),(240,320),(400,480)]:
        a,b=pop_predict(obs,prior,low),pop_predict(obs,prior,high)
        delta=float(np.max(np.abs(a-b)))
        if delta<1e-5:
            return b,delta,high
    raise RuntimeError('Population prior quadrature did not converge')

def select_damping(obs, y, subjects):
    inner=make_outer_folds_from_groups(subjects,4)
    grid=np.linspace(0,1,21)
    pred=obs[:,1,None]+(obs[:,1]-obs[:,0])[:,None]*grid
    # This scalar candidate has no fitted nuisance parameters. Pool its
    # errors on the four fitting-only inner validation partitions.
    losses=np.sum([np.sum((pred[inner==i]-y[inner==i,None])**2,axis=0)
                   for i in np.unique(inner)],axis=0)
    return grid[np.argmin(losses)]

def calibrate(lo,hi, y_cal, cal, scheme):
    score=np.maximum(lo[cal]-y_cal,y_cal-hi[cal])
    q=conformal_quantile(score)
    if scheme=='expansion_only':
        q=max(0,q)
    # Projection to a singleton of the midpoint if a negative expansion
    # would invert a particularly narrow interval.
    halfwidth=(hi[~cal]-lo[~cal])/2
    applied=np.maximum(q,-halfwidth)
    return lo[~cal]-applied,hi[~cal]+applied,q,int(np.sum(q < -halfwidth))

def main():
    out=HERE/'results'
    out.mkdir(exist_ok=False)
    frame=load_frame(REPO/'outputs_nlstt_validation/holdout_results_all_patients.csv',
                     REPO/'data/nlstt_processed/nlstt_three_scan_volume_long_with_metadata.csv',
                     WORK/'bspc-multichain-main/revised_gompertz.csv')
    x=frame[BASE_FEATURES[:8]].to_numpy()
    obs=frame[['logV0','logV1']].to_numpy()
    y=frame.holdout_y_obs.to_numpy()
    v=frame.holdout_V_obs.to_numpy()
    groups=frame.subject_id.to_numpy()
    folds=make_outer_folds_from_groups(groups,5)
    records,audit,pop_audit=[],[],[]
    for fold in range(5):
        test=folds==fold
        calibration=folds==(fold+1)%5
        fit=~(test|calibration)
        ev=~fit
        cal=calibration[ev]
        assert not (set(groups[test]) & set(groups[fit|calibration]))
        assert not (set(groups[calibration]) & set(groups[fit]))
        base=frame.gompertz_bayes_pred_y.to_numpy()
        base_lo=np.log(frame.gompertz_bayes_interval_low_V.to_numpy())[ev]
        base_hi=np.log(frame.gompertz_bayes_interval_high_V.to_numpy())[ev]
        model=tune_candidate_and_lambda(x[fit],y[fit]-base[fit],base[fit]-y[fit],groups[fit])
        corr=model['lambda']*fit_predict_candidate(model['candidate'],x[fit],y[fit]-base[fit],x[ev])[0]
        length,noise=select_gp(x[fit],y[fit],groups[fit])
        gp,gp_lo,gp_hi=gp_fit_predict(x[fit],y[fit],x[ev],length,noise)
        direct,direct_name,direct_lam=fit_direct(x[fit],y[fit],groups[fit],x[ev])
        damping=select_damping(obs[fit],y[fit],groups[fit])
        pers=obs[ev,1]
        damped=pers+damping*(pers-obs[ev,0])
        train=np.column_stack((obs[fit],y[fit]))
        prior=fit_population_prior(train,groups[fit],72)
        for prior_nodes in [96,128,160,200]:
            prior_check=fit_population_prior(train,groups[fit],prior_nodes)
            prior_delta=max(np.abs(prior-prior_check))
            print('Prior quadrature',fold,prior_nodes,prior_delta,flush=True)
            prior=prior_check
            if prior_delta<=.005:
                break
        else:
            raise RuntimeError('Population prior estimate not stable across quadrature grids')
        popdata=[stable_pop_predict(o,prior) for o in obs[ev]]
        pop,pop_lo,pop_hi=np.stack([p[0] for p in popdata]).T
        pop_audit.append({'fold':fold,'fit_trajectories':int(fit.sum()),'fit_patients':len(set(groups[fit])),
             'alpha_median':np.exp(prior[0]),'beta_median':np.exp(prior[1]),
             'max_prior_center_grid_difference':prior_delta,'prior_nodes':prior_nodes,
             'max_forecast_grid_difference':max(p[1] for p in popdata),'max_forecast_nodes':max(p[2] for p in popdata)})
        methods=[('Persistence',pers,pers,pers),('Damped log-linear',damped,damped,damped),
                 ('Direct CT regression',direct,direct,direct),('GP',gp,gp_lo,gp_hi),
                 ('Gompertz',base[ev],base_lo,base_hi),('Population-prior Gompertz',pop,pop_lo,pop_hi),
                 ('Gompertz + residual',base[ev]+corr,base_lo+corr,base_hi+corr)]
        for name,point,lo,hi in methods:
            for scheme in ['expansion_only','signed']:
                l,h,q,projected=calibrate(lo,hi,y[calibration],cal,scheme)
                l,h=np.exp(l),np.exp(h)
                predicted=point[~cal]
                audit.append({'fold':fold,'method':name,'scheme':scheme,'log_quantile':q,
                    'projected_intervals':projected,'damping':damping if name=='Damped log-linear' else np.nan,
                    'direct_model':direct_name if name=='Direct CT regression' else '', 'direct_lambda':direct_lam if name=='Direct CT regression' else np.nan})
                records.append(pd.DataFrame({'fold':fold,'trajectory_id':frame.patient_id[test],
                    'subject_id':groups[test],'method':name,'interval':scheme,'pred_log':predicted,
                    'sq_log':(predicted-y[test])**2,'abs_vol':np.abs(np.exp(predicted)-v[test]),
                    'covered':(l<=v[test])&(v[test]<=h),'width':h-l,
                    'score':[interval_score(o,a,b) for o,a,b in zip(v[test],l,h)],'lower':l,'upper':h}))
        print('Fold',fold,'damping',damping,'population prior medians',np.exp(prior),flush=True)
    pred=pd.concat(records,ignore_index=True)
    old=pd.read_csv(WORK/'bspc-comparison-direct-matched-eight/out_of_fold_predictions.csv').query('interval=="calibrated"')
    chk=old.merge(pred.query('interval=="expansion_only"'),on=['trajectory_id','method','fold'],validate='one_to_one')
    assert len(chk)==1200
    for a,b in [('pred_log_x','pred_log_y'),('interval_low','lower'),('interval_high','upper')]:
        assert np.allclose(chk[a],chk[b],rtol=1e-10,atol=1e-12),(a,b)
    assert pred.groupby(['method','interval']).size().eq(300).all()
    assert pred.groupby(['method','interval']).subject_id.nunique().eq(263).all()
    columns=['sq_log','abs_vol','covered','width','score']
    report=pred.groupby(['method','interval'])[columns].mean()
    report.sq_log=np.sqrt(report.sq_log)
    report=report.rename(columns=dict(zip(columns,['log_rmse','volume_mae_cm3','coverage','mean_width_cm3','interval_score_cm3'])))
    report.to_csv(out/'metrics.csv')
    pd.DataFrame(audit).to_csv(out/'calibration_fold_audit.csv',index=False)
    pd.DataFrame(pop_audit).to_csv(out/'population_prior_audit.csv',index=False)
    baselines=sorted(set(pred.method)-{'Gompertz + residual'})
    contrasts=[]
    for scheme,subset in pred.groupby('interval'):
        contrasts.append(cluster_comparisons(subset.assign(interval='calibrated'),baselines=baselines).assign(scheme=scheme))
    pd.concat(contrasts).to_csv(out/'paired_patient_bootstrap.csv',index=False)
    pred.to_csv(out/'predictions_local.csv',index=False)
    print(report.to_string())

if __name__=='__main__':
    main()

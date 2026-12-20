"""Matched exploratory adaptive intervals with fitting-fold residual scales."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import sys
HERE=Path(__file__).resolve().parent
WORK=HERE.parent
sys.path.insert(0,str(WORK/'bspc-revision'))
from compare_grouped_gp import gp_fit_predict, select_gp, cluster_comparisons
from nlstt_population_residual_pipeline import (BASE_FEATURES, load_frame, make_outer_folds_from_groups,
    tune_candidate_and_lambda, fit_predict_candidate, conformal_quantile, interval_score)
REPO=Path('/Users/zhiqiangkong/Documents/New project/bayesian-pinn-lung-tumor-growth')
frame=load_frame(REPO/'outputs_nlstt_validation/holdout_results_all_patients.csv',
    REPO/'data/nlstt_processed/nlstt_three_scan_volume_long_with_metadata.csv',
    WORK/'bspc-multichain-main/revised_gompertz.csv')
x=frame[BASE_FEATURES[:8]].to_numpy()
y=frame.holdout_y_obs.to_numpy()
v=frame.holdout_V_obs.to_numpy()
pid=frame.subject_id.to_numpy()
fold=make_outer_folds_from_groups(pid,5)
g=frame.gompertz_bayes_pred_y.to_numpy()
persistence=frame.logV1.to_numpy()
change=frame.train_abs_log_growth.to_numpy()
scale_x=np.column_stack((frame.logV1,change))
scale_model=SimpleNamespace(model='ridge',params={'alpha':10.,'poly2':False})

def predict_correction(fit,ev):
    residual=y[fit]-g[fit]
    best=tune_candidate_and_lambda(x[fit],residual,-residual,pid[fit])
    return g[ev]+best['lambda']*fit_predict_candidate(best['candidate'],x[fit],residual,x[ev])[0]

def predict_gp(fit,ev):
    length,noise=select_gp(x[fit],y[fit],pid[fit])
    return gp_fit_predict(x[fit],y[fit],x[ev],length,noise)[0]

def build_gate(f,ev,q_fit,q_ev):
    cut=np.median(change[f])
    weights=np.linspace(0,1,5)
    w_fit=np.empty(len(f))
    w_ev=np.empty(len(ev))
    for high in [True,False]:
        row=(change[f]>=cut)==high
        pred=persistence[f[row],None]+(q_fit[row]-persistence[f[row]])[:,None]*weights
        se=np.mean((pred-y[f[row],None])**2,axis=0)
        ae=np.mean(abs(np.exp(pred)-v[f[row],None]),axis=0)
        w=weights[np.argmin(.5*se/se[0]+.5*ae/ae[0])]
        w_fit[row]=w
        w_ev[(change[ev]>=cut)==high]=w
    return persistence[f]+w_fit*(q_fit-persistence[f]),persistence[ev]+w_ev*(q_ev-persistence[ev])

rows=[]
for i in range(5):
    test=fold==i
    cal=fold==(i+1)%5
    fit=~(test|cal)
    a=np.flatnonzero(fit)
    e=np.flatnonzero(~fit)
    inside=make_outer_folds_from_groups(pid[a],4)
    residual_oof=np.empty(len(a))
    gp_oof=np.empty(len(a))
    for j in range(4):
        held=inside==j
        residual_oof[held]=predict_correction(a[~held],a[held])
        gp_oof[held]=predict_gp(a[~held],a[held])
    r_ev=predict_correction(a,e)
    gp_ev=predict_gp(a,e)
    gated_oof,gated_ev=build_gate(a,e,residual_oof,r_ev)
    is_cal=cal[e]
    for name,oof,pt in [('GP',gp_oof,gp_ev),('Original correction',residual_oof,r_ev),('Gated correction',gated_oof,gated_ev)]:
        variance_fit=np.log(np.maximum(abs(y[a]-oof),.01))
        fitted, fitted_train=fit_predict_candidate(scale_model,scale_x[a],variance_fit,scale_x[e])
        centered=fitted-np.median(fitted_train)
        adaptive=np.exp(np.clip(centered,np.log(.5),np.log(2)))
        for mode,scale,signed in [('Flat symmetric',np.ones(len(e)),False),('Adaptive symmetric',adaptive,False),('Adaptive equal-tailed',adaptive,True)]:
            z=(y[cal]-pt[is_cal])/scale[is_cal]
            lower,upper=(max(0,conformal_quantile(-z,.025)), max(0,conformal_quantile(z,.025))) if signed else (conformal_quantile(abs(z)),)*2
            lo=np.exp(pt[~is_cal]-lower*scale[~is_cal])
            hi=np.exp(pt[~is_cal]+upper*scale[~is_cal])
            point=pt[~is_cal]
            rows.append(pd.DataFrame({'method':name,'mode':mode,'interval':'calibrated','subject_id':pid[test],
                'trajectory_id':frame.patient_id[test], 'sq_log':(point-y[test])**2,'abs_vol':abs(np.exp(point)-v[test]),
                'covered':(lo<=v[test])&(v[test]<=hi),'width':hi-lo,
                'score':[interval_score(vv,ll,hh) for vv,ll,hh in zip(v[test],lo,hi)]}))
    print('Fold complete',i,flush=True)
d=pd.concat(rows,ignore_index=True)
assert d.groupby(['method','mode']).size().eq(300).all()
m=d.groupby(['method','mode'])[['sq_log','abs_vol','covered','width','score']].mean()
m.sq_log=np.sqrt(m.sq_log)
assert np.isclose(m.loc[('Gated correction','Adaptive symmetric'),'abs_vol'],.749807,atol=1e-6)
m.to_csv(HERE/'metrics.csv')
allstats=[]
for mode,p in d.groupby('mode'):
    p=p.copy()
    p.loc[p.method.eq('Gated correction'),'method']='Gompertz + residual'
    allstats.append(cluster_comparisons(p,baselines=('GP','Original correction')).assign(mode=mode))
pd.concat(allstats).to_csv(HERE/'paired.csv',index=False)
print(m.to_string())

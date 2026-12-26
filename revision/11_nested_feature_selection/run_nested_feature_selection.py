"""Retrospective nested feature-set sensitivity with original patient folds.
Run after regenerating reference HMC forecasts using the archived sampler.
The inputs and code are from Git tag v2.0-revision; only aggregate outputs
are exported. Select feature group, family, hyperparameters and shrinkage
jointly on the fitting partition, never on calibration/test outcomes.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from nlstt_population_residual_pipeline import (
    BASE_FEATURES, load_frame, make_outer_folds_from_groups,
    tune_candidate_and_lambda, fit_predict_candidate, conformal_quantile,
    interval_score,
)

def evaluate(df, feature_counts):
    groups=df.subject_id.to_numpy(str)
    folds=make_outer_folds_from_groups(groups,5)
    y=df.holdout_y_obs.to_numpy(float)
    v=df.holdout_V_obs.to_numpy(float)
    bg=df.gompertz_bayes_pred_y.to_numpy(float)
    lo=np.log(df.gompertz_bayes_interval_low_V.to_numpy(float))
    hi=np.log(df.gompertz_bayes_interval_high_V.to_numpy(float))
    r=y-bg
    x=df[BASE_FEATURES].to_numpy(float)
    audit=[]; outputs=[]
    for f in range(5):
        test=folds==f
        cal=folds==(f+1)%5
        fit=~(test|cal)
        ev=cal|test
        assert not(set(groups[test])&set(groups[cal|fit]))
        assert not(set(groups[cal])&set(groups[fit]))
        assert cal.sum()>=19
        options={}
        for n in feature_counts:
            options[n]=tune_candidate_and_lambda(x[fit,:n],r[fit],-r[fit],groups[fit])
        # Deterministic tie rule: retain first (smaller feature count) within 1e-12.
        n=feature_counts[0]
        for j in feature_counts[1:]:
            if options[j]['loss']<options[n]['loss']-1e-12:
                n=j
        best=options[n]
        correction=best['lambda']*fit_predict_candidate(best['candidate'],x[fit,:n],r[fit],x[ev,:n])[0]
        point=bg[ev]+correction; lower=lo[ev]+correction; upper=hi[ev]+correction
        c,t=cal[ev],test[ev]
        q=conformal_quantile(np.maximum.reduce([lower[c]-y[cal],y[cal]-upper[c],np.zeros(cal.sum())]))
        for interval,expansion in [('raw',0.),('calibrated',q)]:
            l,h=np.exp(lower[t]-expansion),np.exp(upper[t]+expansion)
            vv=v[test]
            outputs.append(pd.DataFrame(dict(fold=f+1,interval=interval,sq_log=(point[t]-y[test])**2,abs_vol=np.abs(np.exp(point[t])-vv),covered=(l<=vv)&(vv<=h),width=h-l,score=[interval_score(o,ll,hh) for o,ll,hh in zip(vv,l,h)])))
        row=dict(fold=f+1,features=n,model=best['candidate'].name,shrinkage=best['lambda'],inner_log_rmse=np.sqrt(best['loss']),calibration_log_expansion=q,fit_n=fit.sum(),cal_n=cal.sum(),test_n=test.sum())
        for j,o in options.items():row[f'inner_rmse_{j}']=np.sqrt(o['loss'])
        audit.append(row)
    out=pd.concat(outputs,ignore_index=True)
    assert len(out)==600
    metrics=out.groupby('interval')[['sq_log','abs_vol','covered','width','score']].mean()
    metrics['sq_log']=np.sqrt(metrics['sq_log'])
    metrics=metrics.rename(columns=dict(sq_log='rmse',abs_vol='mae',covered='coverage'))
    return pd.DataFrame(audit),metrics

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import paths
    nested=paths.OUTPUTS/'nested'
    for flag,default in (('holdout',paths.HOLDOUT),('metadata',paths.METADATA),
                         ('revised-hmc',nested/'revised_gompertz_regenerated.csv'),('output',nested/'results')):
        parser.add_argument('--'+flag,type=Path,default=default)
    a=parser.parse_args()
    df=load_frame(a.holdout,a.metadata,a.revised_hmc)
    # Match the revised feature ablation (Table S6), NOT the legacy arithmetic latent mean.
    df['gompertz_pred_V']=np.exp(df.gompertz_bayes_pred_y)
    df['gompertz_pred_relative_interval_width']=df.gompertz_interval_width/df.gompertz_pred_V
    assert len(df)==300 and df.subject_id.nunique()==263
    assert len(df.patient_id.unique())==300
    assert np.isfinite(df[BASE_FEATURES].to_numpy()).all()
    a.output.mkdir(exist_ok=True,parents=True)
    aggregate=[]
    for label,counts in [('fixed_8',[8]),('fixed_10',[10]),('fixed_12',[12]),('nested',[8,10,12])]:
        audit,metrics=evaluate(df,counts)
        print(label,flush=True); print(audit.to_string(index=False),flush=True);print(metrics.to_string(),flush=True)
        audit.to_csv(a.output/f'{label}_folds.csv',index=False)
        aggregate.append(metrics.assign(configuration=label).reset_index())
    pd.concat(aggregate,ignore_index=True).to_csv(a.output/'summary.csv',index=False)
if __name__=='__main__':main()

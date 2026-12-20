"""Apply the same exploratory interval procedures to the original locked draw."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd
HERE=Path(__file__).parent
WORK=HERE.parent
sys.path.insert(0,str(WORK/'nonoverlap'))
from predict import grid_checked,select_gp,gp_fit_predict,tune_candidate_and_lambda,fit_predict_candidate,conformal_quantile
from nlstt_population_residual_pipeline import interval_score,make_outer_folds_from_groups
from compare_grouped_gp import cluster_comparisons
RUN=WORK/'nonoverlap/locked'
d=pd.read_csv(RUN/'features.csv',dtype={'trajectory_id':str,'patient_id':str})
labels=pd.read_csv(RUN/'fit_cal_outcomes.csv',dtype={'trajectory_id':str}).set_index('trajectory_id')
a=np.flatnonzero(d.role.eq('fit'))
cal=np.flatnonzero(d.role.eq('cal'))
e=np.flatnonzero(~d.role.eq('fit'))
is_cal=d.role.to_numpy()[e]=='cal'
y=d.trajectory_id.map(labels.v2_cm3).to_numpy()
v=y.copy()
y=np.log(y)
assert np.isfinite(y[a]).all() and np.isfinite(y[cal]).all() and np.isnan(y[d.role.eq('test')]).all()
v0,v1=d[['v0_cm3','v1_cm3']].to_numpy().T
log0,log1=np.log(v0),np.log(v1)
growth=log1-log0
x=np.column_stack([log0,log1,growth,np.abs(growth),v1/v0,v0,v1,(v0+v1)/2])
pid=d.patient_id.to_numpy()
persistence=log1
change=abs(growth)
g=np.array([grid_checked(np.array([ll0,ll1]))[0][0] for ll0,ll1 in zip(log0,log1)])
scale_x=np.column_stack((log1,change))
scale_model=SimpleNamespace(model='ridge',params={'alpha':10.,'poly2':False})
# Reuse the exact point-fit and gating functions for both evaluations.
src=(HERE/'run.py').read_text()
part=src[src.index('def predict_correction'):src.index('\nrows=[]')]
exec(compile(part,str(HERE/'run.py'),'exec'))
inside=make_outer_folds_from_groups(pid[a],4)
raw_oof=np.empty(len(a))
gp_oof=np.empty(len(a))
for j in range(4):
    held=inside==j
    raw_oof[held]=predict_correction(a[~held],a[held])
    gp_oof[held]=predict_gp(a[~held],a[held])
r=predict_correction(a,e)
gp=predict_gp(a,e)
foof,f=build_gate(a,e,raw_oof,r)
frozen=[]
for name,oof,pt in [('GP',gp_oof,gp),('Original correction',raw_oof,r),('Gated correction',foof,f)]:
    variance=np.log(np.maximum(abs(y[a]-oof),.01))
    test_scale,train_scale=fit_predict_candidate(scale_model,scale_x[a],variance,scale_x[e])
    adaptive=np.exp(np.clip(test_scale-np.median(train_scale),np.log(.5),np.log(2)))
    for mode,scale,signed in [('Flat symmetric',np.ones(len(e)),False),('Adaptive symmetric',adaptive,False),('Adaptive equal-tailed',adaptive,True)]:
        z=(y[cal]-pt[is_cal])/scale[is_cal]
        lower,upper=(max(0,conformal_quantile(-z,.025)),max(0,conformal_quantile(z,.025))) if signed else (conformal_quantile(abs(z)),)*2
        lo=np.exp(pt[~is_cal]-lower*scale[~is_cal])
        hi=np.exp(pt[~is_cal]+upper*scale[~is_cal])
        frozen.append(d.iloc[e[~is_cal]][['trajectory_id','patient_id']].assign(
            method=name,mode=mode,interval='calibrated',pred=pt[~is_cal],lower=lo,upper=hi))
d=pd.concat(frozen,ignore_index=True).rename(columns={'patient_id':'subject_id'})
test=pd.read_csv(RUN/'sealed_test_outcomes.csv',dtype={'trajectory_id':str})
d=d.merge(test,validate='many_to_one')
d['sq_log']=(d.pred-np.log(d.v2_cm3))**2
d['abs_vol']=abs(np.exp(d.pred)-d.v2_cm3)
d['covered']=d.v2_cm3.between(d.lower,d.upper)
d['width']=d.upper-d.lower
d['score']=[interval_score(z,l,h) for z,l,h in zip(d.v2_cm3,d.lower,d.upper)]
m=d.groupby(['method','mode'])[['sq_log','abs_vol','covered','width','score']].mean()
m.sq_log=np.sqrt(m.sq_log)
assert d.groupby(['method','mode']).size().eq(501).all()
assert np.isclose(m.loc[('GP','Adaptive symmetric'),'sq_log'],.18098141659732225)
assert np.isclose(m.loc[('Original correction','Adaptive symmetric'),'sq_log'],.18716808120052142)
m.to_csv(HERE/'confirm_metrics.csv')
stats=[]
for mode,p in d.groupby('mode'):
    p=p.copy()
    p.loc[p.method.eq('Gated correction'),'method']='Gompertz + residual'
    stats.append(cluster_comparisons(p,baselines=('GP','Original correction')).assign(mode=mode))
pd.concat(stats).to_csv(HERE/'confirm_paired.csv',index=False)
print(m.to_string())

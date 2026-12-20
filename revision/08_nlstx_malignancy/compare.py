from pathlib import Path
from types import SimpleNamespace
import pandas as pd,numpy as np,sys
HERE=Path(__file__).resolve().parent
WORK=HERE.parent
from quadrature import grid_checked
from compare_grouped_gp import select_gp,gp_fit_predict
from nlstt_population_residual_pipeline import tune_candidate_and_lambda,fit_predict_candidate,conformal_quantile
from nlstt_population_residual_pipeline import make_outer_folds_from_groups,interval_score
d=pd.read_csv(HERE/'scaled.csv')
assert len(d)==1232
d['diam']=np.sqrt(d['Bounding box width (pixels)']*d.dx*d['Bounding box height (pixels)']*d.dy)
require_same_uid='--all-single-target' not in sys.argv
d=d.groupby('PID').filter(lambda f:len(f)==3 and set(f.study_yr)=={0,1,2} and f.fold.nunique()==1 and f.diam.notna().all() and (not require_same_uid or f['Abnormality UID'].nunique()==1))
s=d.pivot(index='PID',columns='study_yr',values='diam')
info=d.groupby('PID').first().loc[s.index]
fold=info.fold.to_numpy();pid=s.index.to_numpy()
# Preserve the volume-scale mechanistic model through a monotone spherical proxy.
vs=np.pi/6*(s.to_numpy()/10)**3
v0,v1,v=vs.T
y=np.log(v)
l0,persistence=np.log(vs[:,:2]).T
delta=persistence-l0
change=abs(delta)
x=np.column_stack([l0,persistence,delta,change,v1/v0,v0,v1,(v0+v1)/2])
g=np.array([grid_checked(z)[0][0] for z in np.log(vs[:,:2])])
scale_x=np.column_stack([persistence,change])
model=SimpleNamespace(model='ridge',params={'alpha':10.,'poly2':False})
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

to_mm=lambda z:10*np.cbrt(6*np.exp(z)/np.pi)
rows=[]
for i in sorted(set(fold)):
 a=np.flatnonzero((fold!=i)&(fold!=(i+1)%5));e=np.flatnonzero(~np.isin(np.arange(len(fold)),a));cal=fold[e]!=(i)
 inner=make_outer_folds_from_groups(pid[a],4)
 rr=np.empty(len(a));gg=rr.copy()
 for j in range(4):
  m=inner==j
  rr[m]=predict_correction(a[~m],a[m]);gg[m]=predict_gp(a[~m],a[m])
 r=predict_correction(a,e);gp=predict_gp(a,e)
 gate,pt=build_gate(a,e,rr,r)
 for name,train,pred in [('Persistence',persistence[a],persistence[e]),('GP',gg,gp),('Gompertz',g[a],g[e]),('Residual',rr,r),('Gated',gate,pt),('Gated flat intervals',gate,pt)]:
  ss,st=fit_predict_candidate(model,scale_x[a],np.log(np.maximum(abs(y[a]-train),.01)),scale_x[e])
  scale=np.ones(len(e)) if name=='Gated flat intervals' else np.exp(np.clip(ss-np.median(st),np.log(.5),np.log(2)))
  q=conformal_quantile(abs(y[e[cal]]-pred[cal])/scale[cal])
  h=e[~cal];z=pred[~cal];lo=to_mm(z-q*scale[~cal]);hi=to_mm(z+q*scale[~cal]);obs=s.to_numpy()[h,2];est=to_mm(z)
  rows.extend(zip(pid[h],[name]*len(h),info.malignancy.to_numpy()[h],obs,est,lo,hi,est-obs,np.log(est/obs),lo<=obs,obs<=hi,hi-lo,[interval_score(o,l,u) for o,l,u in zip(obs,lo,hi)]))
res=pd.DataFrame(rows,columns='PID method class observed_mm predicted_mm lower_mm upper_mm err logerr left right width score'.split())
res[res.method.isin(['GP','Gompertz','Persistence','Residual'])].to_csv(HERE/('oof269.csv' if require_same_uid else 'oof319.csv'),index=False)

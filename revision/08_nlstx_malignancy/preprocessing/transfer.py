"""Fit on NLSTx box proxies, apply to held-out patients' mask-derived volumes."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from types import SimpleNamespace
from quadrature import grid_checked
from compare_grouped_gp import select_gp,gp_fit_predict
from nlstt_population_residual_pipeline import tune_candidate_and_lambda,fit_predict_candidate,make_outer_folds_from_groups
root=Path(__file__).resolve().parent
d=pd.read_csv(root/'scaled.csv')
d=d.groupby('PID').filter(lambda f:len(f)==3 and set(f.study_yr)=={0,1,2} and f.fold.nunique()==1)
d['proxy']=np.pi/6*(np.sqrt(d['Bounding box width (pixels)']*d.dx*d['Bounding box height (pixels)']*d.dy)/10)**3
p=d.pivot(index='PID',columns='study_yr',values='proxy').dropna()
m=pd.read_csv(root/'mask_audit.csv').query("status=='candidate'")
m=m.groupby(['PID','study_yr']).filter(lambda g:len(g)==1)
m=m.pivot(index='PID',columns='study_yr',values='vol_cm3').dropna()
m=m.loc[m.index.intersection(p.index)]
assert len(m)>0
original=len(p)
s=pd.concat([p,m])
pid=s.index.to_numpy()
v0,v1,v=s.to_numpy().T;y=np.log(v)
l0,persistence=np.log(s.to_numpy()[:,:2]).T
delta=persistence-l0;change=abs(delta)
x=np.column_stack([l0,persistence,delta,change,v1/v0,v0,v1,(v0+v1)/2])
g=np.array([grid_checked(z)[0][0] for z in np.log(s.to_numpy()[:,:2])])
src=(root/'compare.py').read_text()
exec(src[src.index('def predict_correction'):src.index('to_mm=lambda')])
fold=d.groupby('PID').fold.first().loc[pid].to_numpy()
pos=np.arange(len(fold))
rows=[]
for i in np.unique(fold[original:]):
 a=np.flatnonzero((pos<original)&(fold!=i)&(fold!=(i+1)%5))
 e=np.flatnonzero((pos>=original)&(fold==i))
 assert set(pid[a]).isdisjoint(pid[e])
 inner=make_outer_folds_from_groups(pid[a],4)
 rr=np.empty(len(a))
 for j in range(4):
  held=inner==j
  rr[held]=predict_correction(a[~held],a[held])
 r=predict_correction(a,e)
 _,gate=build_gate(a,e,rr,r)
 for method,z in [('GP',predict_gp(a,e)),('Persistence',persistence[e]),('Gompertz',g[e]),('Residual',r),('Gated',gate)]:
  rows.extend(zip([method]*len(e),z-y[e],np.exp(z)-v[e]))
res=pd.DataFrame(rows,columns=['method','logerr','err'])
out=res.groupby('method').agg(n=('err','size'),log_volume_RMSE=('logerr',lambda a:np.sqrt(np.mean(a**2))),volume_MAE_cm3=('err',lambda a:np.mean(abs(a))))
out.to_csv(root/'volume_transfer.csv')
print(out)

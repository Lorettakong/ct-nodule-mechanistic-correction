import os
from pathlib import Path
import numpy as np,pandas as pd,sys
from scipy.stats import spearmanr
src=Path(__file__).resolve().parent
sys.path.insert(0,str(src.parent))
import paths
here=paths.OUTPUTS/'growth_strata_events'
here.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(paths.CORE))
from compare_grouped_gp import evaluate
from nlstt_population_residual_pipeline import BASE_FEATURES,load_frame
repo=paths.REPO
rng=np.random.default_rng(20261217)
def read(f):return pd.read_csv(paths.require(f))
mapdf=read(paths.MAP_PATIENT_LEVEL)
m=mapdf.set_index('trajectory_id')
x=read(paths.MATCHED_PREDICTIONS)
g=x.query("method=='Gompertz' and interval=='calibrated'").set_index('trajectory_id')
r=x.query("method=='Gompertz + residual' and interval=='calibrated'").set_index('trajectory_id').copy()
r['ref']=g.pred_log;r['pred']=r.pred_log;r['y']=np.log(r.observed_volume)
m['ref']=m.gompertz_map_pred_y;m['pred']=m.map_correction_pred_y;m['y']=m.holdout_y_obs
out=[];assoc=[]
for name,d in [('HMC',r),('MAP',m)]:
 d['gain']=abs(d.ref-d.y)-abs(d.pred-d.y);d['bias']=d.pred-d.y;d['improved']=(d.gain>1e-12).astype(float)
 for cov,col in [('early_log_growth','train_log_growth'),('initial_volume','V0')]:
  assoc.append([name,cov,spearmanr(d.gain,m.loc[d.index,col]).statistic])
 for group,f in d.groupby('growth_class'):
  cols=['improved','bias']+(['covered','width','score'] if name=='HMC' else [])
  vals=f.groupby('subject_id')[cols].sum().to_numpy(float);counts=f.groupby('subject_id').size().to_numpy()
  boot=[]
  for block in range(50):
   idx=rng.integers(len(counts),size=(100,len(counts)))
   boot.extend(vals[idx].sum(axis=1)/counts[idx].sum(axis=1)[:,None])
  for c,v,(lo,hi) in zip(cols,f[cols].mean(),np.quantile(boot,[.025,.975],axis=0).T):out.append([name,group,len(f),f.subject_id.nunique(),c,v,lo,hi])
pd.DataFrame(out,columns='analysis group n patients metric estimate lower95 upper95'.split()).to_csv(here/'strata.csv',index=False)
pd.DataFrame(assoc,columns=['analysis','covariate','spearman']).to_csv(here/'association.csv',index=False)
fair=read(paths.PRIMARY_BENCHMARKS/'predictions_local.csv').query("interval=='expansion_only'").copy()
fair['v1']=fair.trajectory_id.map(m.V1);fair['v2']=fair.trajectory_id.map(m.V2)
locked=read(paths.LOCKED/'frozen_predictions_local.csv').query("interval=='calibrated'").merge(read(paths.LOCKED/'sealed_test_outcomes.csv'),on='trajectory_id').merge(read(paths.LOCKED/'features.csv'),on='trajectory_id').rename(columns={'v1_cm3':'v1','v2_cm3':'v2','interval_low':'lower','interval_high':'upper'})
events=[]
for cohort,d in [('300',fair),('501',locked)]:
 for method,p in d.groupby('method'):
  assert len(p)==int(cohort) and p.v1.notna().all()
  cut=1.25*p.v1;obs=p.v2>=cut;fc=np.exp(p.pred_log)>=cut
  se=fc[obs].mean();sp=(~fc[~obs]).mean()
  events.append([cohort,method,int(obs.sum()),len(p)-obs.sum(),se,sp,(se+sp)/2,1-se,((p.lower<=cut)&(p.upper>=cut)).mean()])
pd.DataFrame(events,columns='cohort method events nonevents sensitivity specificity balanced_accuracy miss interval_crosses'.split()).to_csv(here/'events.csv',index=False)
audit=read(paths.MATCHED_FOLD_AUDIT).query("method=='Gompertz + residual'").set_index('fold')
folds=[]
for i,p in r.groupby('fold'):
 c=(i+1)%5
 folds.append([i+1,r[~r.fold.isin([i,c])].subject_id.nunique(),r[r.fold==c].subject_id.nunique(),p.subject_id.nunique(),audit.loc[i,'calibration_log_expansion'],p.covered.mean(),p.width.mean(),(p.width/np.exp(p.pred)).mean(),np.log(p.interval_high/p.interval_low).mean()])
pd.DataFrame(folds,columns='fold fit cal test quantile coverage width relative_width log_width'.split()).to_csv(here/'folds.csv',index=False)
seg=Path(os.environ.get('BSPC_NLSTSEG_IDS', src/'seg-source.csv'))
if seg.exists():  # NLSTSeg participant list (public IDC metadata); optional
    cand=r[r.subject_id.isin(pd.read_csv(seg).PatientID)]
    assert len(cand)==23
    print('candidates',cand.growth_class.value_counts().to_dict())
else:
    print('NLSTSeg participant list not found; skipping the linkage count')
frame=load_frame(paths.HOLDOUT,paths.METADATA,paths.require(paths.HMC_FORECASTS))
frame['gompertz_pred_V']=np.exp(frame.gompertz_bayes_pred_y)
frame['gompertz_pred_relative_interval_width']=frame.gompertz_interval_width/frame.gompertz_pred_V
features=[]
for k in [8,10,12]:
 z=x if k==8 else evaluate(frame,residual_features=BASE_FEATURES[:k],gp_features=BASE_FEATURES[:8])[0]
 for kind,p in z[z.method=='Gompertz + residual'].groupby('interval'):
  features.append([k,kind,np.sqrt(p.sq_log.mean()),(np.exp(p.pred_log)-p.observed_volume).abs().mean(),p.covered.mean(),p.width.mean(),p.score.mean()])
pd.DataFrame(features,columns='inputs interval rmse mae coverage width score'.split()).to_csv(here/'features.csv',index=False)
# Reuse the patient partitions and fitted models, change only the calibration unit.
import inspect,compare_grouped_gp
source=inspect.getsource(evaluate).replace('q = conformal_quantile(scores)','q = conformal_quantile(pd.Series(scores).groupby(groups[cal]).max().to_numpy())')
scope=vars(compare_grouped_gp).copy()
exec(source,scope)
rows=[]
for rule,p in [('trajectory',x),('patient maximum',scope['evaluate'](frame,residual_features=BASE_FEATURES[:8],gp_features=BASE_FEATURES[:8])[0])]:
 z=p.query("interval=='calibrated' and method=='Gompertz + residual'")
 rows.append([rule,z.subject_id.nunique(),z.groupby('subject_id').covered.all().mean(),z.covered.mean(),z.width.mean(),z.score.mean()])
pd.DataFrame(rows,columns='rule patients simultaneous marginal width score'.split()).to_csv(here/'patient_max.csv',index=False)

from pathlib import Path
from types import SimpleNamespace
import ast
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import ndtri, ndtr
from scipy.optimize import brentq
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
import paths
OUT=paths.OUTPUTS/'nested'
OUT.mkdir(parents=True,exist_ok=True)
# Extract unchanged dependency-free functions from the archived source.
for file,names in [('run_multichain_gompertz.py',{'potential','sample','split_rhat'}),('run_revised_hmc.py',{'observation_quantile'})]:
    tree=ast.parse((D/file).read_text())
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(D/file),'exec'))
old=pd.read_csv(paths.HOLDOUT)
arch=pd.read_csv(paths.CORE/'hmc_multichain_diagnostics.csv').set_index('patient_id')
ids=sorted(old.patient_id)
assert ids==list(arch.index) and len(ids)==300
cohort=pd.read_csv(paths.MODEL_INPUT)
wide=cohort.pivot(index='patient_id',columns='t_rel',values='V_obs').loc[ids]
v=wide.to_numpy(dtype=np.float32)
# Datasets.py casts volume and log volume to float32 before conversion to float64.
y=np.log(v)
assert np.allclose(old.set_index('patient_id').loc[ids,'holdout_y_obs'],y[:,2],atol=1e-7,rtol=1e-6)
args=SimpleNamespace(seed=20261215,step=.125,sigma=.2,prior_scale=.5,warmup=500,draws=1500)
samples,acc=sample(np.ones(len(ids)),y[:,:2].astype(float),args)
a=.2*np.exp(.5*samples[...,0]); b=.05*np.exp(.5*samples[...,1]); y0=y[:,0,None,None].astype(float)+.5*samples[...,2]
latent=y0*np.exp(-2*b)-a*np.expm1(-2*b)/b
rows=[]; diags=[]
for i,pid in enumerate(ids):
    draws=latent[i].ravel()
    lo,hi=np.exp([observation_quantile(draws,args.sigma,q) for q in (.025,.975)])
    rows.append(dict(patient_id=pid,holdout_y_obs=float(y[i,2]),holdout_V_obs=float(v[i,2]),gompertz_bayes_pred_y=draws.mean(),gompertz_bayes_pred_V=np.exp(draws).mean(),gompertz_bayes_interval_low_V=lo,gompertz_bayes_interval_high_V=hi,gompertz_bayes_interval_width_V=hi-lo,gompertz_bayes_covered_95CI_V=int(lo<=v[i,2]<=hi)))
    diags.append(dict(patient_id=pid,min_chain_acceptance=acc[i].min(),**{f'rhat_{k}':split_rhat(z[i]) for k,z in [('alpha',a),('beta',b),('y0',y0),('forecast',latent)]}))
df=pd.DataFrame(rows)
diag=pd.DataFrame(diags).set_index('patient_id')
print('Maximum absolute discrepancies versus archived HMC diagnostics:')
print((diag-arch).abs().max().to_string())
print('Exact acceptance match',np.allclose(diag.min_chain_acceptance,arch.min_chain_acceptance,atol=1e-14,rtol=0))
df.to_csv(OUT/'revised_gompertz_regenerated.csv',index=False)
diag.to_csv(OUT/'hmc_diagnostics_regenerated.csv')
# Also provide the forecasts and chains under the names used by the other steps.
HMC=paths.HMC_FORECASTS.parent
HMC.mkdir(parents=True,exist_ok=True)
df.to_csv(paths.HMC_FORECASTS,index=False)
np.savez_compressed(HMC/'chains.npz',ids=np.array(ids),alpha=a,beta=b,y0=np.broadcast_to(y0,latent.shape),forecast=latent)

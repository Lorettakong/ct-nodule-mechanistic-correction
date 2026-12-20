"""Audit the NLSTt evaluation and update all back-transformed metrics."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).parent
WORK=ROOT.parent
STATS=ROOT/'stats'
OUT=WORK/'overleaf-prediction-unified'
REPO=Path('/Users/zhiqiangkong/Documents/New project/bayesian-pinn-lung-tumor-growth')
sys.path.insert(0,str(WORK/'bspc-revision'))
from compare_grouped_gp import cluster_comparisons, evaluate
from nlstt_population_residual_pipeline import BASE_FEATURES, load_frame, make_outer_folds_from_groups

meta=REPO/'data/nlstt_processed/nlstt_three_scan_volume_long_with_metadata.csv'
holdout=REPO/'outputs_nlstt_validation/holdout_results_all_patients.csv'
hmc=WORK/'bspc-multichain-main/revised_gompertz.csv'
data=pd.read_csv(WORK/'bspc-comparison-direct-matched-eight/out_of_fold_predictions.csv')
fair=pd.read_csv(WORK/'fair-baselines/results/predictions_local.csv')
cols=['trajectory_id','subject_id','fold']
assert data.groupby('method').size().ge(300).all()
oldkeys=set(data[cols].itertuples(index=False,name=None))
assert len(oldkeys)==300
for method,rows in fair.query("interval == 'expansion_only'").groupby('method'):
    assert set(rows[cols].itertuples(index=False,name=None))==oldkeys,len(rows)
assert fair.method.nunique()==7

metadata=pd.read_csv(meta)
relevant=metadata[metadata.trajectory_id.isin(data.trajectory_id.unique())]
assert len(relevant)==900
assert np.array_equal(relevant[['study_year','t_rel']].to_numpy()[:,0],
                      relevant[['study_year','t_rel']].to_numpy()[:,1])
wide=relevant.pivot(index='trajectory_id',columns='study_year',values='V_obs_cm3')
assert list(wide.columns)==[0,1,2] and wide.notna().all().all()
model_input=pd.read_csv(REPO/'data/nlstt_processed/nlstt_three_scan_volume_model_input.csv')
checked=model_input[model_input.patient_id.isin(wide.index)].pivot(index='patient_id',columns='t_rel',values='V_obs')
assert list(checked.columns)==[0,1,2] and np.allclose(checked.loc[wide.index],wide,rtol=1e-6)
assert np.allclose(data.observed_volume,data.trajectory_id.map(wide[2]),rtol=1e-6)
raw_gold=data.query("method == 'Gompertz' & interval == 'raw'").set_index('trajectory_id').sort_index()
old_width=raw_gold.width/raw_gold.pred_volume
data['pred_volume']=np.exp(data.pred_log)
data['abs_vol']=(data.pred_volume-data.observed_volume).abs()
g=data.query("method == 'Gompertz' & interval == 'raw'").set_index('trajectory_id').sort_index()
relative_width=g.width/g.pred_volume
growth=np.log(wide.loc[g.index,1]/wide.loc[g.index,0])
residual=np.log(g.observed_volume)-g.pred_log
def top(series):
    return series.sort_index().sort_values(ascending=False,kind='stable').iloc[:100]
ga=top(growth.abs())
gw=top(relative_width)
hard=set(ga.index)|set(gw.index)
oldhard=set(ga.index)|set(top(old_width).index)
assert len(ga)==len(gw)==100
audit={
 'time_values':[0,1,2],'trajectories':len(wide),'subjects':data.subject_id.nunique(),
 'distinct_primary_models_in_fair_scale_check':int(fair.method.nunique()),
 'n_hard_before':len(oldhard),'n_hard':len(hard),'n_remaining':300-len(hard),
 'n_hard_membership_changed':len(hard^oldhard),'n_both_top100':len(set(ga.index)&set(gw.index)),
 'growth_cut':float(ga.iloc[-1]),'width_cut':float(gw.iloc[-1]),
 'growth_boundary_count':int((growth.abs()==ga.iloc[-1]).sum()),
 'width_boundary_count':int((relative_width==gw.iloc[-1]).sum()),
 'pearson_rel_width':float(pearsonr(relative_width,residual).statistic),
 'spearman_rel_width':float(spearmanr(relative_width,residual).statistic)
}
cohort_folds=data.drop_duplicates('trajectory_id').set_index('trajectory_id')
folds=make_outer_folds_from_groups(cohort_folds.subject_id,5)
assert np.array_equal(folds,cohort_folds.fold)
audit['folds']=[]
for k in range(5):
    partitions=[cohort_folds[cohort_folds.fold.eq(k)],cohort_folds[cohort_folds.fold.eq((k+1)%5)],
                cohort_folds[~cohort_folds.fold.isin([k,(k+1)%5])]]
    test,cal,fit=partitions
    assert sum(x.subject_id.nunique() for x in partitions)==263
    assert len(cal)>=19
    audit['folds'].append(dict(fold=k,fit=len(fit),cal=len(cal),test=len(test),
                               cal_order=int(np.ceil((len(cal)+1)*.95))))
audit['growth_boundary_rule']='descending magnitude, ties resolved by trajectory ID; median ties in upper group'
known=pd.read_csv(REPO/'outputs_nlstt_validation/paper_outputs_population_residual/case_examples_selected_patients.csv')
p1=data.query("method == 'Gompertz' & interval == 'calibrated'").set_index('trajectory_id')
p2=data.query("method == 'Gompertz + residual' & interval == 'calibrated'").set_index('trajectory_id')
audit['illustrative_signed_log_residuals']=[
 [float(np.log(p1.loc[k,'observed_volume'])-p1.loc[k,'pred_log']),
  float(np.log(p2.loc[k,'observed_volume'])-p2.loc[k,'pred_log'])] for k in known.patient_id]
maps=pd.read_csv(WORK/'bspc-map-revised/nlstt_8603_map_patient_level.csv')
assert np.allclose(np.exp(maps.gompertz_map_pred_y),maps.gompertz_map_pred_V)
assert np.allclose(np.exp(maps.map_correction_pred_y),maps.map_correction_pred_V)
legacy=pd.read_csv(REPO/'outputs_nlstt_validation/nlstt_population_residual_patient_level.csv').set_index('patient_id')
for prefix in ['nls','residual_map']:
    audit[f'legacy_{prefix}_max_vol_difference']=float(np.max(np.abs(np.exp(legacy[prefix+'_pred_y'])-legacy[prefix+'_pred_V'])))
(STATS/'audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit),flush=True)

covs=['sq_log','abs_vol','covered','width','score']
def summary(frame):
    avg=frame[frame.interval.eq('calibrated')].groupby('method')[covs].mean()
    avg.sq_log=np.sqrt(avg.sq_log)
    avg['n']=frame[frame.interval.eq('calibrated')].groupby('method').size()
    return avg
summary(data).to_csv(STATS/'main.csv')
subset=data[data.trajectory_id.isin(hard)]
remaining=data[~data.trajectory_id.isin(hard)]
summary(subset).to_csv(STATS/'challenge.csv')
summary(remaining).to_csv(STATS/'remaining.csv')
cluster_comparisons(data).to_csv(STATS/'paired_main.csv',index=False)
def paired(frame,label):
    result=cluster_comparisons(frame,baselines=('Gompertz',))
    result.insert(0,'stratum',label)
    result.insert(1,'n',frame.trajectory_id.nunique())
    return result
groups=[paired(subset,'All')]
groups.extend(paired(f,k) for k,f in subset.groupby('growth_class'))
volume=wide.loc[sorted(hard),0]
large=set(volume[volume.ge(volume.median())].index)
groups.append(paired(subset[~subset.trajectory_id.isin(large)],'Below baseline median'))
groups.append(paired(subset[subset.trajectory_id.isin(large)],'At/above baseline median'))
pd.concat(groups).to_csv(STATS/'paired_challenge.csv',index=False)
pd.concat([paired(f,k) for k,f in data.groupby('growth_class')]).to_csv(STATS/'paired_growth.csv',index=False)

frame=load_frame(holdout,meta,hmc)
frame['gompertz_pred_V']=np.exp(frame.gompertz_bayes_pred_y)
frame['gompertz_pred_relative_interval_width']=frame.gompertz_interval_width/frame.gompertz_pred_V
ablations=[]
for n in (10,12):
    forecasts,_=evaluate(frame,residual_features=BASE_FEATURES[:n],gp_features=BASE_FEATURES[:8])
    ablations.append(summary(forecasts).loc['Gompertz + residual'].rename(n))
pd.DataFrame(ablations).to_csv(STATS/'ablation.csv')

fig,axs=plt.subplots(1,3,figsize=(9,2.7),layout='constrained')
for ax,x,title in zip(axs,[g.pred_log,growth,relative_width],
                      ['(a) Gompertz log point forecast','(b) Two-scan log growth','(c) Relative interval width']):
    ax.scatter(x,residual,s=11,alpha=.48,color='#315b7d',linewidth=0)
    ax.axhline(0,color='#555',lw=.8,ls='--')
    ax.set_xlabel(title,fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[['right','top']].set_visible(False)
axs[0].set_ylabel('Observed minus predicted log-volume',fontsize=8)
fig.savefig(OUT/'bspc_revision_residual_diagnostics.png',dpi=300,bbox_inches='tight')
plt.close(fig)

sys.path.insert(0,str(WORK))
import build_bspc_figures as figure_helpers
figure_helpers.OUT=OUT
figure_helpers.PRED=data
figure_helpers.cases()

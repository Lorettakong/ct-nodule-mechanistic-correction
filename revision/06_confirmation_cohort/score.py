"""Score the already-frozen predictions and export aggregate results only."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT.parent))
import paths
RUN=paths.LOCKED
sys.path.insert(0,str(paths.CORE))
from compare_grouped_gp import cluster_comparisons
from nlstt_population_residual_pipeline import interval_score

def run():
    stored=RUN/'frozen_predictions_local.csv'
    pred=pd.read_csv(stored,dtype={'trajectory_id':str,'patient_id':str})
    assert len(pred)==501*6
    assert not pred.duplicated(['trajectory_id','method','interval']).any()
    assert pred.groupby('trajectory_id').size().eq(6).all()
    assert np.isfinite(pred[['pred_log','pred_volume','interval_low','interval_high']]).all().all()
    assert (pred.interval_high>=pred.interval_low).all()
    lock=hashlib.sha256(stored.read_bytes()).hexdigest()
    (RUN/'prediction_sha256.txt').write_text(lock+'\n')
    test=pd.read_csv(RUN/'sealed_test_outcomes.csv',dtype={'trajectory_id':str})
    assert set(pred.trajectory_id)==set(test.trajectory_id)
    pred=pred.merge(test,validate='many_to_one').rename(columns={'patient_id':'subject_id'})
    pred['sq_log']=(pred.pred_log-np.log(pred.v2_cm3))**2
    pred['abs_vol']=(pred.pred_volume-pred.v2_cm3).abs()
    pred['covered']=pred.v2_cm3.between(pred.interval_low,pred.interval_high)
    pred['width']=pred.interval_high-pred.interval_low
    pred['score']=[interval_score(v,l,h) for v,l,h in zip(pred.v2_cm3,pred.interval_low,pred.interval_high)]
    metrics=pred.groupby(['method','interval'])[['sq_log','abs_vol','covered','width','score']].mean()
    metrics.sq_log=np.sqrt(metrics.sq_log)
    metrics=metrics.rename(columns={'sq_log':'log_rmse','abs_vol':'volume_mae_cm3','covered':'coverage_fraction',
                                    'width':'mean_width_cm3','score':'mean_interval_score_cm3'})
    metrics.to_csv(RUN/'test_metrics.csv')
    paired=cluster_comparisons(pred,seed=20261217)
    paired.to_csv(RUN/'paired_patient_bootstrap.csv',index=False)
    test_labels=test.merge(pd.read_csv(RUN/'membership_local.csv',dtype={'trajectory_id':str,'patient_id':str}),validate='one_to_one')
    counts=test_labels.groupby('growth_class').agg(trajectories=('trajectory_id','size'),patients=('patient_id','nunique'))
    counts.to_csv(RUN/'test_growth_counts.csv')
    print(metrics.to_string(float_format=lambda x:f'{x:.5f}'))
    print(paired.to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    print(counts.to_string())
    print('hash',lock)

if __name__=='__main__':
    run()

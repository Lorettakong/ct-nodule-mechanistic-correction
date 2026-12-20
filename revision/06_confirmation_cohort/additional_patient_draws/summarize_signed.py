from pathlib import Path
import subprocess
from zipfile import ZipFile
import pandas as pd
import numpy as np

root=Path(__file__).parent
path=root/'signed_calibration.csv'
v=pd.read_csv(path)
assert len(v)==20 and v.seed.nunique()==5
primary=pd.read_csv(root/'aggregate/metrics.csv').set_index(['seed','method'])
exp=v.query("scheme=='expansion_only'").set_index(['seed','method'])
assert np.allclose(exp.coverage,primary.loc[exp.index,'covered'])
assert np.allclose(exp.interval_score_cm3,primary.loc[exp.index,'score'])
s=v.query("scheme=='signed'").set_index(['seed','method'])
cols=['coverage','coverage_gap','width_cm3','interval_score_cm3']
for method in ['Gompertz + residual','GP']:
    a=exp.xs(method,level='method')
    b=s.xs(method,level='method')
    print(method)
    print(pd.concat([a[cols].add_suffix('_expansion'),b[cols].add_suffix('_signed')],axis=1).to_string())
    print('mean signed change', (b[cols]-a[cols]).mean().to_dict())
print('Signed comparison, proposed minus GP')
print((s.xs('Gompertz + residual',level='method')[cols]-s.xs('GP',level='method')[cols]).to_string())
subprocess.run([__import__('sys').executable,str(root/'summarize.py')],check=True,stdout=subprocess.DEVNULL)
out=root.parents[2]/'outputs/BSPC_patient_sampling_sensitivity.zip'
with ZipFile(out,'a') as z:
    z.write(path,path.name)
    for f in ['check_signed_calibration.py','summarize_signed.py']:
        z.write(root/f,f)
    z.writestr('SIGNED_CALIBRATION.txt','Both GP and the residual model were evaluated with the signed calibration score on the same fitting/calibration/test partitions. Signed adjustment can shrink raw intervals when the calibration quantile is negative. Predictions and splits are identical across rules. This is an exploratory follow-on sensitivity, and the manuscript is unchanged.\n')
with ZipFile(out) as z:
    assert z.testzip() is None

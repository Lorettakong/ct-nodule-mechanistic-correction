"""Freeze the patient assignment and separate out the test outcome file."""
from pathlib import Path
from itertools import combinations
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import paths
ROOT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--membership',type=Path,default=ROOT/'membership.csv',
                    help='frozen partition (trajectory_id, patient_id, role); pass --audit to rebuild it instead')
parser.add_argument('--audit',action='store_true',help='rebuild the partition from the development audit')
args=parser.parse_args()
from audit_development import POOL, MAP, pool, pool_patients

RUN=paths.LOCKED
RUN.mkdir(exist_ok=False)
if args.audit:
    args.membership=None
if args.membership:
    manifest=pd.read_csv(args.membership,dtype=str)
    excluded,logs,groups=set(),[],{}
    size=None
else:
    from audit_development import perform_audit
    groups,logs,suspected=perform_audit()
    assert not suspected
    excluded=set.union(*groups.values())
    eligible=pool[~pool.patient_id.isin(excluded)]
    size=eligible.groupby('patient_id').size()
    rng=np.random.default_rng(20261217)
    patients=iter(rng.permutation(np.array(sorted(size.index))))
    assignment={}
    for group,quota in [('fit',300),('cal',175),('test',500)]:
        count=0
        while count<quota:
            patient=next(patients)
            assignment[patient]=group
            count+=size.loc[patient]
    manifest=eligible[eligible.patient_id.isin(assignment)].assign(role=lambda x:x.patient_id.map(assignment))
member={r:set(x.patient_id) for r,x in manifest.groupby('role')}
assert all(not a & b for a,b in combinations(member.values(),2))
assert not excluded & set(manifest.patient_id)
map_ids=set(pd.read_csv(paths.require(MAP),usecols=['trajectory_id'],dtype=str).trajectory_id)
assert set(manifest.trajectory_id) <= map_ids
manifest.to_csv(RUN/'membership_local.csv',index=False)
pd.DataFrame(logs).to_csv(RUN/'development_sources.csv',index=False)
report={'eligible_pool_patients':len(pool_patients),'eligible_pool_trajectories':len(pool),
        'membership_source':'frozen file' if args.membership else 'development audit',
        'excluded_patients_union':len(excluded) if not args.membership else None,
        'remaining_patients':len(size) if size is not None else None,
        'remaining_trajectories':int(size.sum()) if size is not None else None,'prior_MAP_overlap_test_trajectories':int(manifest.role.eq('test').sum()),
        'exclusions_by_source':{k:len(v) for k,v in groups.items()},
        'partitions':{role:{'trajectories':int((manifest.role==role).sum()),'patients':len(ids)} for role,ids in member.items()},
        'overlaps_between_partitions':0,'overlap_with_audited_development':0}
(RUN/'audit.json').write_text(json.dumps(report,indent=2))
fingerprints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [
 ROOT/'protocol.txt', ROOT/'audit_development.py',ROOT/'prepare.py',RUN/'membership_local.csv',POOL,MAP,
 paths.CORE/'nlstt_population_residual_pipeline.py',paths.CORE/'compare_grouped_gp.py']}
(RUN/'freeze_hashes.json').write_text(json.dumps(fingerprints,indent=2))
rows=pd.read_csv(POOL,dtype={'trajectory_id':str,'patient_id':str}).merge(manifest,validate='one_to_one')
features=rows[['trajectory_id','patient_id','role','v0_cm3','v1_cm3']]
features.to_csv(RUN/'features.csv',index=False)
cols=['trajectory_id','v2_cm3','growth_class']
rows[rows.role.ne('test')][cols].to_csv(RUN/'fit_cal_outcomes.csv',index=False)
rows[rows.role.eq('test')][cols].to_csv(RUN/'sealed_test_outcomes.csv',index=False)
check=features[features.role.eq('test')].sample(frac=1,random_state=20261218).drop_duplicates('patient_id').head(40)
assert len(check)==40
check[['trajectory_id']].to_csv(RUN/'hmc_check_membership.csv',index=False)
print(json.dumps(report,indent=2))

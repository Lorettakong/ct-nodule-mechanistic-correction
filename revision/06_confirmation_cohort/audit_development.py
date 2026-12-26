"""Audit patient membership without reading outcome fields."""
from collections import defaultdict
from pathlib import Path
import csv
import os
import re
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paths  # noqa: E402

# The audit scans the authors' earlier development outputs. SHARED is the folder
# that holds this repository next to those outputs; they are not distributed.
REPO = paths.REPO
SHARED = Path(os.environ.get('BSPC_SHARED', REPO.parent))
POOL = paths.ELIGIBLE_POOL
MAIN = paths.HOLDOUT
MAP = paths.MAP_PATIENT_LEVEL
COLUMNS = {'patient_id','trajectory_id','subject_id','nodule_id','pid','nodid','nlst_id','node_id'}
pool = pd.read_csv(POOL, usecols=['trajectory_id','patient_id'],dtype=str)
trajectory_to_patient = pool.set_index('trajectory_id',verify_integrity=True).patient_id.to_dict()
pool_patients = set(pool.patient_id)
id_map = {**trajectory_to_patient, **{pid:pid for pid in pool_patients}}
id_re = re.compile(r'(?<!\d)(\d{6}_\d+)(?!\d)')

def identifiers(path):
    matches=set()
    with path.open(newline='',encoding='utf-8-sig',errors='replace') as handle:
        reader=csv.reader(handle)
        header=next(reader,[])
        positions=[i for i,name in enumerate(header) if name.strip().lower() in COLUMNS]
        if positions:
            for row in reader:
                for idx in positions:
                    if idx < len(row):
                        key=row[idx].strip()
                        if key in id_map:
                            matches.add(id_map[key])
    return matches

def perform_audit():
    main=identifiers(MAIN)
    map_subjects=identifiers(MAP)
    assert len(main)==263 and map_subjects==pool_patients and len(pool)==8603
    paths=defaultdict(list)
    for parent in (SHARED, REPO):
        paths['BSPC source 800'].append(parent/'data/nlstt_processed/nlstt_three_scan_trajectory_summary.csv')
        for directory in ('outputs_nlstt_validation','outputs_naive_baselines','outputs_population_baselines_300'):
            paths['Prior BSPC and pilot predictions'] += list((parent/directory).rglob('*.csv'))
    paths['Other NLSTt model development'] += [p for p in (SHARED/'outputs_nlstt_adaptive_uq_paper').rglob('*.csv')
        if not any('deeplesion' in part.lower() for part in p.relative_to(SHARED).parts)]
    for directory in ('outputs_nlstt_hmc_gompertz_bayes','outputs_nlstt_nls','outputs_nlstt_residual_map',
                      'outputs_nlstt_uq_gompertz_bayes'):
        paths['Earlier individual modeling runs'] += list((SHARED/directory).glob('*.csv'))
    groups={'Main 300':main}
    logs=[]
    for label, files in paths.items():
        pooled=set()
        for path in sorted(set(files)):
            subjects=identifiers(path)
            if label=='Earlier individual modeling runs':
                subjects |= {id_map[key] for key in id_re.findall(path.name) if key in id_map}
            if subjects:
                logs.append({'group':label,'path':str(path.relative_to(SHARED)), 'matched_subjects':len(subjects)})
                pooled |= subjects
        groups[label]=pooled
    suspected=[row for row in logs if row['matched_subjects']>2200]
    return groups,logs,suspected

if __name__=='__main__':
    groups, logs, suspected=perform_audit()
    excluded=set.union(*groups.values())
    print('Pool',len(pool),len(pool_patients),'excluded',len(excluded),'available',len(pool_patients-excluded))
    for label,members in groups.items():
        print(label,len(members),len(members & groups['Main 300']))
    for row in sorted(logs,key=lambda row: -row['matched_subjects'])[:20]:
        print(row)
    print('Very broad matches',suspected[:10])

"""Apply the frozen adaptive symmetric protocol to all five fixed patient splits."""
import itertools
from functools import lru_cache

# Keep the single-split scoring and fit/cal outcome separation identical.
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
confirmation = (HERE / "confirm.py").read_text()
setup = confirmation[:confirmation.index("RUN=WORK")]
evaluation = confirmation[confirmation.index("a=np.flatnonzero"):confirmation.index("assert d.groupby")]
exec(compile(setup, str(HERE / "confirm.py"), "exec"))

from audit_development import POOL, perform_audit

prior = (WORK / "nonoverlap/seed_sensitivity/run.py").read_text()
alloc = prior[prior.index("def allocate"):prior.index("def fit_predict")]
exec(compile(alloc, "seed_sensitivity/run.py", "exec"))
evaluation = evaluation.replace(
    "for mode,scale,signed in [('Flat symmetric',np.ones(len(e)),False),('Adaptive symmetric',adaptive,False),('Adaptive equal-tailed',adaptive,True)]:",
    "for mode,scale,signed in [('Adaptive symmetric',adaptive,False)]:",
).replace("test=pd.read_csv(RUN/'sealed_test_outcomes.csv',dtype={'trajectory_id':str})",
          "test=outcomes.loc[test_ids,['v2_cm3']].reset_index()")
grid_checked = lru_cache(maxsize=None)(lambda a, b, _grid=grid_checked: _grid(np.array([a,b])))
evaluate = compile(evaluation.replace("grid_checked(np.array([ll0,ll1]))", "grid_checked(ll0,ll1)"),
                   str(HERE / "confirm.py"), "exec")
groups, _, suspect = perform_audit()
assert not suspect
excluded = set.union(*groups.values())
pool = pd.read_csv(POOL, dtype={'trajectory_id': str, 'patient_id': str})
eligible = pool.loc[~pool.patient_id.isin(excluded)]
features = eligible[['trajectory_id','patient_id','v0_cm3','v1_cm3']]
outcomes = eligible.set_index('trajectory_id')
metrics, paired, counts = [], [], []
for seed in range(20261219, 20261224):
    d = allocate(features, seed)
    members = [set(g.patient_id) for _, g in d.groupby('role')]
    assert all(a.isdisjoint(b) for a, b in itertools.combinations(members, 2))
    assert set(d.patient_id).isdisjoint(excluded)
    test_ids = d.loc[d.role.eq('test'), 'trajectory_id']
    counts.append(d.groupby('role').agg(trajectories=('trajectory_id','size'),
                                        patients=('patient_id','nunique')).assign(seed=seed))
    assert len(test_ids) == 500
    labels = outcomes.loc[d.loc[~d.role.eq('test'), 'trajectory_id'], ['v2_cm3']]
    exec(evaluate)
    assert d.groupby('method').size().eq(500).all()
    metrics.append(m.assign(seed=seed))
    d.loc[d.method.eq('Gated correction'), 'method'] = 'Gompertz + residual'
    paired.append(cluster_comparisons(d, seed=seed, baselines=('GP','Original correction')).assign(seed=seed))
    pd.concat(metrics).rename(columns={'sq_log':'log_rmse','abs_vol':'volume_mae'}).to_csv(HERE/'repeat_metrics.csv')
    pd.concat(paired, ignore_index=True).to_csv(HERE/'repeat_paired.csv', index=False)
    pd.concat(counts).to_csv(HERE/'repeat_counts.csv')
    print(seed, m.round(5).to_string(), flush=True)

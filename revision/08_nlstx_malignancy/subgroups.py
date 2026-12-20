from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
visits = pd.read_csv(root / "scaled.csv")
metrics, effects = [], []
methods = ["Persistence", "GP", "Gompertz", "Residual"]
for size, archive in [(319, "all_single_target_metrics.csv"), (269, "metrics.csv")]:
    preds = pd.read_csv(root / f"oof{size}.csv")
    assert len(preds) == size * 4 and not preds.duplicated(["PID", "method"]).any()
    patients = preds.drop_duplicates("PID").set_index("PID")
    v = visits[visits.PID.isin(patients.index)]
    ids = v.groupby("PID")["Abnormality UID"].nunique()
    assert (v.groupby("PID").size() == 3).all() and v.groupby("PID").malignancy.nunique().eq(1).all()
    labels = v.groupby("PID").malignancy.first()
    assert labels.equals(patients["class"].reindex(labels.index).rename("malignancy"))
    assert int((ids > 1).sum()) == (50 if size == 319 else 0)
    assert labels[ids > 1].eq("M").all()
    assert (labels=="B").sum()==245 and (labels=="M").sum()==size-245
    diam = np.sqrt(v["Bounding box width (pixels)"]*v.dx*v["Bounding box height (pixels)"]*v.dy)
    truth=v.assign(diameter=diam).query("study_yr==2").set_index("PID").diameter
    np.testing.assert_allclose(preds.PID.map(truth),preds.observed_mm)
    if size == 319:
        stable_patients = set(ids[ids==1].index)
    else:
        assert stable_patients == set(patients.index)
    prev = pd.read_csv(root/archive).set_index(["subset","method"])
    for label, part in [("All",preds),("B",preds[preds["class"]=="B"]),("M",preds[preds["class"]=="M"])]:
        for name in methods:
            d = part[part.method==name]
            y,p,l,u = (d[k].to_numpy() for k in ["observed_mm","predicted_mm","lower_mm","upper_mm"])
            assert (l<=u).all()
            vals = [len(d),np.sqrt(np.mean(np.log(p/y)**2)),np.mean(abs(p-y)),np.mean((l<=y)&(y<=u)),np.mean(u-l),np.mean(u-l+40*(np.maximum(l-y,0)+np.maximum(y-u,0)))]
            np.testing.assert_allclose(vals,prev.loc[(label,name)].to_numpy(float),rtol=1e-7,atol=1e-8)
            metrics.append([size,label,name,*vals])
        if size==269 and label!="M":
            continue
        errors=part.assign(ae=(part.predicted_mm-part.observed_mm).abs()).pivot(index="PID",columns="method",values="ae")
        delta=(errors.Residual-errors.Gompertz).to_numpy()
        rng=np.random.default_rng(20261217)
        draws=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(axis=1)
        effects.append([size,label,len(delta),delta.mean(),*np.quantile(draws,[.025,.975])])
pd.DataFrame(metrics,columns="fit group method n log_RMSE MAE_mm coverage width_mm interval_score_mm".split()).to_csv(root/"subgroup_metrics.csv",index=False)
result=pd.DataFrame(effects,columns="fit group n delta_MAE_mm lower95 upper95".split())
result.to_csv(root/"paired_bootstrap.csv",index=False)
print(result.to_string(index=False))

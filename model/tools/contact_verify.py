"""Read-only verification of contact trajectories, case summaries and the Colab replay."""
import csv
from io import BytesIO
import json

import numpy as np

import contact as model
import contact_cloudcheck as cloud
from contact_run import provenance
from emergence_metrics import TOL
from ramified_geometry import endpoints


STAGES = {"primary": model.FIRST, "replication": model.FRESH,
          "paired": model.FIRST, "freshpairs": model.FRESH}
MAIN = ("original_on", "both", "contact")
METRICS = ("leaders", "held30", "held60", "hit30", "hit60", "at60", "lost", "rmst60")


def key(r):
    return r["cohort"], r["case"], int(r["dose"]), int(r["radius"])


def table(name, index=key):
    with (model.OUT/(name+".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    mapped = {index(r):r for r in rows}
    if len(mapped) != len(rows):
        raise ValueError("Duplicate rows in "+name)
    return mapped


def equal(x, y, context):
    np.testing.assert_allclose(float(x), float(y), rtol=0., atol=1.e-10, err_msg=str(context))


def combine(rows):
    values = {k:int(sum(float(r[k]) for r in rows)) for k in METRICS[:-1]}
    values["rmst60"] = sum(w*float(r["rmst60"]) for w,r in zip((1,2),rows,strict=True))/3.
    return values


def tracks(data, n):
    """Calculate retention, first arrivals and departures directly from all live tips."""
    tips = data["tips"]
    soma = data["soma"][:,None]
    d = data["length"] if "length" in data else np.zeros(tips.shape[:-1])
    dist = np.linalg.norm(tips,axis=-1)
    if "angle" in data:
        _, end = endpoints(tips-soma,d,data["angle"])
        dist = np.minimum(dist,np.where(d>0.,np.linalg.norm(end+soma,axis=-1),np.inf))
    assert tips.shape == (721, n, 6, 2) and d.shape == (721,n,6)
    length = np.linalg.norm(tips-soma,axis=-1)
    gain = length[96:]-length[0]
    next_best = np.sort(gain,axis=-1)[:,:,[-2]]
    ok = (gain >= 5.-TOL) & (gain-next_best >= 2.-TOL)
    held = np.logical_and.accumulate(ok,axis=0).any(2)
    hit = (dist<=2.).any(2)
    ever = np.logical_or.accumulate(hit,axis=0)
    times = np.where(ever[-1],hit.argmax(0)/12.,60.)
    totals = dict(leaders=held[24].sum(),held30=held[264].sum(),held60=held[-1].sum(),
                  hit30=ever[360].sum(),hit60=ever[-1].sum(),at60=hit[-1].sum(),
                  lost=(ever & ~hit).any(0).sum(),rmst60=times.mean())
    return totals, (tips,d,dist)


def audit(job, data, dist, saved):
    _,case,dose,_,groups = job
    row = json.loads(data["audit"].item())
    assert key(row) == job[:4]
    for field,value in row.items():
        if field in ("cohort","case"):
            continue
        if saved is not None:
            equal(saved[field],value,(job,field))
        assert np.isfinite(value), (job,field)
        if field.endswith("_error") or field in ("primary_excess","secondary_excess",
                                                  "replay_mass","replay_local"):
            assert abs(value) < 1.e-8, (job,field,value)
    assert row["min_pool"] >= -1.e-10 and 0. <= row["peak_trace"] <= 1.
    assert row["adjusted_extension10"] <= row["input_extension10"]+1.e-9
    assert row["adjusted_withdrawal10"] <= row["input_withdrawal10"]+1.e-9
    spec = model.CASES[case]
    if not spec.daughters:
        dist = np.linalg.norm(data["tips"],axis=-1)
    sensed = (dist[:-1] <= spec.radius) & (dose > 0)
    np.testing.assert_array_equal(data["touched"],sensed)
    trace = data["trace"]
    assert 0. <= trace.min() <= trace.max() <= 1.
    prior = np.concatenate([np.zeros_like(trace[:1]),trace[:-1]])
    expected = np.where(sensed,1.-(1.-prior)*np.exp(-5./spec.on),prior*np.exp(-5./spec.off))
    np.testing.assert_allclose(trace,expected,rtol=0.,atol=1.e-12)
    equal(row["touched_cells"],sensed.any((0,2)).sum(),job)
    equal(row["mean_contact_min"],sensed.any(2).sum()/(12.*8*len(groups)),job)
    equal(row["peak_trace"],trace.max(),job)
    return row


def parity(stage, groups, before, after):
    """Both runs must coincide through the first patch contact within each preparation."""
    def first(track):
        hit = (track[2] <= 2.).reshape(721,len(groups),-1).any(2)
        return np.where(hit.any(0),hit.argmax(0),721)
    a,b = first(before),first(after)
    np.testing.assert_array_equal(a,b,err_msg=stage+" first contacts")
    for title,x,y in zip(("tips","length"),before[:2],after[:2],strict=True):
        error = np.abs(x-y).reshape(721,len(groups),-1).max(2)
        bad = (np.arange(721)[:,None] <= a) & (error != 0.)
        if bad.any():
            t,g = np.argwhere(bad)[0]
            raise AssertionError((stage,title,groups[g],"divergence at frame",t,
                                  "first arrival",a[g],"error",error[t,g]))
    print(stage,len(groups),"preparations exactly equal through first contact, frames",a.min(),a.max())


def local():
    summary = table("summary")
    ablation = table("ablation",lambda r:(r["cohort"],r["case"]))
    audits = table("audit")
    jobs = list(model.design())
    assert len(jobs) == len(summary) == 29 and len(ablation) == 8 and len(audits) == 19
    extra = [("freshpairs",c,10000,60,model.FRESH) for c in ("anchor","broadcast")]
    results, previous, checks = {}, {}, []
    for job in jobs+extra:
        stage,case,dose,radius,groups = job
        k = job[:4]
        with np.load(BytesIO(model.path(job).read_bytes()),allow_pickle=False) as data:
            metadata = json.loads(data["meta"].item())
            for name,value in provenance(job).items():
                assert metadata[name]==value, (job,name)
            np.testing.assert_array_equal(data["groups"], groups)
            totals,track = tracks(data,8*len(groups))
            if case not in model.BASELINES:
                check = audit(job,data,track[2],audits[k] if job in jobs else None)
                checks.append(check)
        if job in jobs:
            assert int(summary[k]["n_cells"]) == 8*len(groups)
            for metric,value in totals.items():
                equal(summary[k][metric],value,(k,metric))
        if k[:2] in ablation:
            row = ablation[k[:2]]
            assert int(row["n"]) == 8*len(groups)
            for metric in totals.keys() & row.keys():
                equal(row[metric],totals[metric],(k,metric))
        results[k] = totals
        if stage in STAGES:
            if case=="both":
                previous[stage] = track
            if case=="contact":
                parity(stage,groups,previous.pop(stage),track)
    assert not previous and len(checks)==21 and len(results)==31
    print("Verified inputs and outcomes of 29 planned jobs and 2 additional component runs")
    for k in ("feedback_error","budget_error","pool_mass_error"):
        print("Largest",k,max(r[k] for r in checks))
    for case in ("both","anchor","broadcast","contact"):
        pair = [ablation[s,case] for s in ("paired","freshpairs")]
        print("Matched ablation",case,{m:sum(int(r[m]) for r in pair) for m in ("leaders","held30","held60","hit60","lost")})
    time = table("time",lambda r:(r["case"],round(12*float(r["min"]))))
    assert len(time) == 721*len(MAIN)
    for case in MAIN:
        totals = combine([results[s,case,10000,60] for s in model.COLAB_CASES])
        for metric,column,t in (("leaders","held_from_8",10),("held30","held_from_8",30),
                                ("held60","held_from_8",60),("hit30","ever_contact",30),
                                ("hit60","ever_contact",60),("at60","in_contact",60)):
            assert totals[metric] == int(time[case,12*t][column]), (case,metric)
        print("Local",case,totals)
    return summary


def cloud_check(summary):
    report = table("colab_check",lambda r:(key(r),r["metric"]))
    outputs = cloud.notebook()
    values = {}
    for stage,cases in model.COLAB_CASES.items():
        values.update(cloud.colab_rows(stage,outputs[stage],cases,STAGES[stage],False))
    assert len(values)==7 and len(report)==119
    same = 0
    for k,metrics in values.items():
        for name,value in metrics.items():
            row = report[k,name]
            local_value = float(summary[k][name])
            equal(row["colab"],value,(k,name))
            equal(row["windows"],local_value,(k,name))
            equal(row["difference"],value-local_value,(k,name))
            places = 0 if name in cloud.COUNTS else 8
            agree = value == float(f"{local_value:.{places}f}")
            assert int(row["decimal_places"]) == places
            assert str(agree) == row["agrees_at_display_precision"]
            same += int(agree)
    print("Verified Colab comparison",same,"of",len(report),"values match at displayed precision")
    for case in MAIN:
        print("Colab",case,combine([values[s,case,10000,60] for s in model.COLAB_CASES]))


if __name__ == "__main__":
    cloud_check(local())

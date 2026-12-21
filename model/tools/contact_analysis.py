"""Compare archived contact-stabilization trajectories with the same starting cells.

The movement model never sees these scores. Counts in summary.csv refer to
cells except joint60 (preparations) and births and pruned (branch events).
Cell count differences become fractions in paired.csv. The additional paired
retention columns give raw cell counts, regardless of leader identity. All
intervals resample whole eight-cell preparations. Use --partial during runs.
"""
import argparse
import csv
from io import BytesIO
import json

import numpy as np

import contact as model
from emergence_metrics import score, TOL
from membrane_compare_analysis import interval
from ramified_score import evaluate
from stability_analysis import (CELL_COUNTS, COUNTS, HEADER, OUTCOMES, PAIR_HEADER,
                                PAIR_METRICS, persistence)


def write(name, rows, fields):
    columns = dict.fromkeys(fields)
    for row in rows:
        columns.update(dict.fromkeys(row))
    with (model.OUT/(name+".csv")).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def retention(tips, soma, leaders):
    """Track the original leader's gain and the strongest *other* arm at each sample."""
    length = np.linalg.norm(tips-soma[:, None], axis=-1)
    gain = length[96:] - length[0]
    arm = np.maximum(leaders, 0)
    top = gain[:, np.arange(len(leaders)), arm]
    others = np.where(arm[:, None] == np.arange(6), -np.inf, gain).max(2)
    ok = (leaders >= 0) & (top >= 5.-TOL) & (top-others >= 2.-TOL)
    held = np.logical_and.accumulate(ok, axis=0)
    np.testing.assert_array_equal(held[24], leaders >= 0)
    return {f"held{minute}":held[12*minute-96].copy() for minute in (30, 60)}


def collect(partial=False):
    with (model.OUT.parent/"stability"/"summary.csv").open(encoding="utf-8-sig") as stream:
        prior = {(r["cohort"],r["case"],int(r["dose"]),int(r["radius"])):r
                 for r in csv.DictReader(stream)}
    summaries, preps, audits = [], [], []
    starts, runs = {}, {}
    for job in model.design():
        stage, case, dose, radius, groups = job
        groups = tuple(groups)
        key = stage, case, dose, radius
        h = dict(zip(HEADER, key))
        if key in runs:
            raise ValueError(f"Repeated condition {key}")
        path = model.path(job)
        if partial and not path.is_file():
            print("Pending", path.name, flush=True)
            continue
        with np.load(BytesIO(path.read_bytes()), allow_pickle=False) as z:
            meta = json.loads(z["meta"].item())
            if any(meta[k] != v for k,v in h.items()) or tuple(meta["groups"]) != groups:
                raise ValueError(f"Incorrect trajectory metadata for {path}")
            if "groups" in z:
                np.testing.assert_array_equal(z["groups"],groups)
            data = {k:z[k] for k in ("tips","soma","expr","caps","length","angle") if k in z}
            if case not in model.BASELINES:
                audit = json.loads(z["audit"].item())
                if any(k in audit and audit[k] != v for k,v in h.items()):
                    raise ValueError(f"Incorrect audit metadata for {path}")
                audits.append({**h, **audit})
                diag = {k:float(z[k].item()) for k in ("ca_sd","top_share")}
            else:
                diag = {k:prior[key][k] for k in ("ca_sd","top_share")}
        if case != "original_on":
            ca, share = float(diag["ca_sd"]), float(diag["top_share"])
            if not (np.isfinite(ca) and ca >= 0. and 0. <= share <= 1.):
                raise ValueError(f"Invalid calcium or release diagnostics in {path}")
        tips, soma = data["tips"], data["soma"]
        if case != "original_on" and not {"length","angle"} <= data.keys():
            raise ValueError(f"Missing branch geometry in {path}")
        layout = (tips[0].copy(), soma, data["expr"], data["caps"])
        for x,y in zip(layout, starts.setdefault((groups,radius),layout)):
            np.testing.assert_array_equal(x,y,err_msg=f"Starting states diverged in {path}")
        m = evaluate(data, groups)
        leaders = score(tips,soma)["leader"]
        held = retention(tips, soma, leaders)
        m.update(persistence(tips, soma, leaders))
        for name,flag in {"leaders":leaders>=0, **held}.items():
            np.testing.assert_array_equal(m[name],flag.reshape(-1,8).sum(1))
        runs[key] = groups, m, leaders, held
        totals = {k:int(x.sum()) if k in (*COUNTS,"n2024_arrival") else
                  (np.nanmean(x) if np.isfinite(x).any() else np.nan) for k,x in m.items()}
        if case in model.BASELINES:
            for metric,value in totals.items():
                np.testing.assert_allclose(value,float(prior[key][metric]),atol=1.e-10,rtol=0.,
                                           equal_nan=True,err_msg=f"{path.name} {metric}")
        summaries.append(dict(**h,n_preps=len(groups),n_cells=len(leaders),**totals,**diag))
        preps.extend(dict(**h,group=g,**{k:x[i] for k,x in m.items()}) for i,g in enumerate(groups))
        print(stage,case,dose,*(totals[k] for k in ("leaders","held30","held60","hit30",
                                                   "hit60","at60","lost")),
              round(totals["rmst60"],4),flush=True)
    return summaries,preps,audits,runs


def contrasts(cases):
    """Compare the added rule with every alternative and each control with the prior model."""
    if "contact" in cases:
        for ref in cases:
            if ref != "contact":
                yield "contact",ref
    if "both" in cases:
        for case in cases:
            if case not in ("both","contact"):
                yield ("both",case) if case in model.BASELINES else (case,"both")


def paired(runs):
    effects, comparisons = [], []
    panels = [(s,(s,),d,r) for s,d,r in dict.fromkeys((s,d,r) for s,_,d,r in runs)]
    panels += [("pooled",("primary","replication"),10000,60),
               ("matched_pooled",("paired","freshpairs"),10000,60)]
    for stage,parts,dose,radius in panels:
        cases = [c for s,c,d,r in runs if (s,d,r) == (parts[0],dose,radius)
                 and all((p,c,dose,radius) in runs for p in parts)]
        for case,ref in contrasts(cases):
            h = dict(cohort=stage,case=case,dose=dose,reference=ref,radius=radius)
            tests = [runs[s,case,dose,radius] for s in parts]
            refs = [runs[s,ref,dose,radius] for s in parts]
            groups = tuple(g for t in tests for g in t[0])
            if len(set(groups)) != len(groups) or groups != tuple(g for r in refs for g in r[0]):
                raise ValueError(f"Unmatched or repeated preparation in {h}")
            detail = {side+"_"+key:np.concatenate([run[3][key] for run in batches])
                      for side,batches in (("test",tests),("reference",refs))
                      for key in ("held30","held60")}
            transitions = {}
            for key in PAIR_METRICS:
                delta = np.concatenate([a[1][key].astype(float)-b[1][key] for a,b in zip(tests,refs)])
                if key in CELL_COUNTS:
                    delta /= 8.
                if not np.isfinite(delta).all():
                    continue
                lo,hi = interval(delta)
                if key in ("held30","held60"):
                    x,y = detail["test_"+key],detail["reference_"+key]
                    changes = dict(maintained=int((x&y).sum()),gained=int((x&~y).sum()),
                                   lost=int((~x&y).sum()),neither=int((~x&~y).sum()))
                    np.testing.assert_allclose(delta.mean(),(changes["gained"]-changes["lost"])/len(x))
                    transitions[key] = changes
                effects.append(dict(**h,metric=key,difference=delta.mean(),lower=lo,upper=hi,
                                    **transitions.get(key,{})))
            a = np.concatenate([t[2] for t in tests])
            b = np.concatenate([r[2] for r in refs])
            outcomes = np.select([(a<0)&(b<0), a<0, b<0, a==b], OUTCOMES[:4], OUTCOMES[4])
            print(stage,dose,case,"vs",ref,*(f"{k}={int((outcomes==k).sum())}" for k in OUTCOMES),
                  transitions,flush=True)
            if len(parts) == 1:  # Pooled comparisons reuse the same individual cells.
                for i,result in enumerate(outcomes):
                    comparisons.append(dict(**h,group=groups[i//8],cell=i%8+1,
                                            test_leader=a[i]+1 if a[i]>=0 else "",
                                            reference_leader=b[i]+1 if b[i]>=0 else "",
                                            outcome=result,**{k:int(v[i]) for k,v in detail.items()}))
    return effects,comparisons


def main(partial=False):
    summaries,preps,audits,runs = collect(partial)
    if not runs:
        print("No completed runs yet")
        return
    effects,comparisons = paired(runs)
    model.OUT.mkdir(parents=True,exist_ok=True)
    write("summary",summaries,HEADER)
    write("preparations",preps,HEADER)
    write("audit",audits,HEADER)
    write("paired",effects,(*PAIR_HEADER,"metric","difference","lower","upper"))
    write("leaders",comparisons,(*PAIR_HEADER,"group","cell","test_leader","reference_leader","outcome"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    main(parser.parse_args().partial)

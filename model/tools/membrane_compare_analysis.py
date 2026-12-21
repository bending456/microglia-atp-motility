"""Paired summaries, exact eight-preparation bootstrap and identity checks."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations_with_replacement
from math import factorial, prod
from io import BytesIO
from pathlib import Path
import json
import numpy as np
from membrane_compare_score import evaluate
from emergence_metrics import score
from emergence_summary import write

OUT = Path(__file__).resolve().parents[1]/"results/membrane_compare"
TOTALS = {"leaders", "hit10", "leader_first", "nearest_leaders", "tied_first",
          "with_lead_arrived", "end", "lost", "lost_after30", "new_losses",
          *(f"{k}{m}" for k in ("hit","joint") for m in (30,45,60))}
REFS = {"membrane_off":["original_on","original_off","membrane_on"],
        "membrane_on":["original_on"], "original_off":["original_on"],
        "membrane_fit_pause_off":["fit_pause_on","fit_pause_off","original_on"],
        "membrane_fit_slow_off":["fit_slow_on","fit_spare_on","fit_slow_off","original_on"],
        "equal_off":["original_on","membrane_off"], "shared_off":["original_on","membrane_off"],
        "fit_pause_off":["fit_pause_on"],"fit_slow_off":["fit_slow_on","fit_spare_on"]}


@lru_cache(None)
def weights(n):
    if n==8:
        mult = np.array([np.bincount(ix, minlength=n)
                         for ix in combinations_with_replacement(range(n), n)])
        mass = np.array([factorial(n)//prod(factorial(x) for x in row) for row in mult])
        assert mass.sum() == n**n
    else:
        mult = np.random.default_rng(20261221).multinomial(n, np.full(n,1/n), size=20000)
        mass = np.ones(len(mult), dtype=int)
    return mult, mass


def interval(delta):
    mult, mass = weights(len(delta))
    values = (mult @ delta)/len(delta)
    order = values.argsort()
    ix = np.searchsorted(np.cumsum(mass[order]), np.array([.025,.975])*mass.sum())
    return values[order[ix]]


def summarize(values):
    return {k: int(v.sum()) if k in TOTALS else
            (np.nanmean(v) if np.isfinite(v).any() else np.nan)
            for k,v in values.items()}


def paired(a,b):
    for key in ("leaders","advance","early","path10","hit30","hit60","joint60","rmst60",
                "v2024_arrival","near_duty","other_duty"):
        v = (a[key]-b[key]).astype(float)
        if not np.isfinite(v).all():
            continue
        if key in ("leaders","hit30","hit60"):
            v = v/8.
        lo, hi = interval(v)
        yield dict(metric=key, diff=v.mean(), low=lo, high=hi,
                   below=int((v < -1.e-8).sum()), above=int((v > 1.e-8).sum()))


def cohorts(groups):
    if groups[0]==501:
        yield "replication", slice(None)
    else:
        yield "original", slice(8)
        if len(groups)==16:
            yield "additional", slice(8,16)
            yield "combined", slice(None)


def analyze():
    preps, summaries, pairs, cells, times, speeds = [], [], [], [], [], []
    runs = defaultdict(dict)
    for path in sorted((OUT/"runs").glob("*.npz")):
        with np.load(BytesIO(path.read_bytes())) as z:
            meta=json.loads(z["meta"].item())
            tips,soma,allowed=z["tips"],z["soma"],z["enabled"]
        case, dose, radius, groups = (meta[k] for k in ("case","dose","radius","groups"))
        info = dict(case=case,dose=dose,radius=radius)
        values = evaluate(tips,soma,groups)
        growth = score(tips,soma)
        closest = np.linalg.norm(tips[0],axis=-1).argmin(-1)
        active = allowed[:120].mean(axis=0)
        near = active[np.arange(len(soma)),closest]
        values["near_duty"]=near.reshape(-1,8).mean(1)
        values["other_duty"]=((active.sum(1)-near)/5.).reshape(-1,8).mean(1)
        for i,g in enumerate(groups):
            preps.append(dict(**info, group=g, **{k:v[i] for k,v in values.items()}))
            for c in range(8):
                j=i*8+c
                cells.append(dict(**info, group=g, cell=c+1, leader=growth["leader"][j],
                    nearest=growth["nearest"][j], contact=growth["contact"][j],
                    minutes=growth["restricted_min"][j],near_duty=near[j]))
        for name, sl in cohorts(groups):
            selected={k:v[sl] for k,v in values.items()}
            n=len(groups[sl])
            row = dict(cohort=name, **info, n=n, **summarize(selected))
            summaries.append(row)
            runs[name,dose,radius][case]=selected
            if name=="original" and dose==10000 and radius==60:
                hit=(np.linalg.norm(tips[:,:64],axis=-1).min(-1)<=2.)
                joint=hit.reshape(-1,8,8).all(2)
                cum=np.logical_or.accumulate(hit,axis=0)
                ever=np.logical_or.accumulate(joint,axis=0)
                for j in range(len(tips)):
                    times.append(dict(case=case,minute=j/12.,arrived=cum[j].sum(),
                        current=hit[j].sum(),joint=joint[j].sum(),joint_so_far=ever[j].sum()))
    for (name,d,r),config in runs.items():
        for case, refs in REFS.items():
            if case not in config: continue
            for ref in refs:
                if ref not in config: continue
                for diff in paired(config[case],config[ref]):
                    pairs.append(dict(cohort=name,dose=d,radius=r,case=case,ref=ref,**diff))
    for r in (40,60):
        for case in runs["original",10000,r]:
            for rule in ("arrival","movie"):
                v = [runs["original",d,r][case]["v2024_"+rule] for d in (1000,3000,10000)]
                if not np.isfinite(v).all():
                    raise ValueError(f"Missing speed at {r} μm for {case}")
                means=np.mean(v,axis=1)
                speeds.append(dict(case=case,radius=r,rule=rule,v1=means[0],v3=means[1],
                    v10=means[2],mae=np.abs(means-[1.54,1.22,.97]).mean()))
    for label, rows in (("summary",summaries),("preparations",preps),("cells",cells),
                        ("paired",pairs),("course",times),("speed",speeds)):
        write(OUT/(label+".csv"),rows)
    print(len(preps),"preparations,",len(cells),"cell trajectories,",len(summaries),"summaries")
    for row in summaries:
        if row["cohort"]=="original" and row["dose"]==10000 and row["radius"]==60:
            print(row["case"],*(f"{row[k]:.3f}" for k in ("leaders","hit30","hit60","joint60",
                  "rmst60","early","advance","near_duty","other_duty")))


if __name__=="__main__":
    analyze()

"""Paired process-recruitment challenge at fixed 100-fold tissue transfer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import patch
import numpy as np

from exposure_focal import GROUPS, RADII, sr, factors, params, correlated, kinetics, paths, field
from exposure_observer import observe
from hierarchy_analysis import contacts, validate
from recruitment_motion import recruited

OUT = Path(__file__).resolve().parents[1]/"results/recruitment"
RATIO = 31.6/37.3
DOSES = (1000,3000,10000)


@dataclass(frozen=True)
class Case:
    mode: str = "switch"
    expression: float = 1.
    pi: float = 1.
    capacity: float = 1.
    motion: str = "ou1"
    half: float = .6
    tau: float = 30.


BASE = Case(mode="continuous")
SWITCH = Case()
# Changes are global per cohort, never functions of dose, distance or observer.
PANEL = {"baseline":BASE,"mean":Case(mode="mean"),"switch":SWITCH,
         "frequent":Case(half=.3),"sparse":Case(half=1.),
         "short":Case(tau=10.),"long":Case(tau=90.),
         "reserve":Case(capacity=1.5),"quiet":Case(motion="ou_low"),
         "quiet_weak":Case(motion="ou_low", pi=.5)}
for prefix,case in (("open",BASE),("gate",SWITCH)):
    for name,factor in (("low",.5),("slice",.71),("high",2.)):
        PANEL[f"{prefix}_{name}"] = replace(case,expression=factor)
    for name,gain in (("weak",.5),("strong",2.)):
        PANEL[f"{prefix}_{name}"] = replace(case,pi=gain)
WIDE = ("baseline","switch","mean","quiet","quiet_weak","reserve")
CONTROLS = {"proxy":replace(SWITCH,expression=RATIO)}


def save(file, rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/file).open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def chemistry(case):
    mp = params("adapted")
    mp.k_pi3k *= case.pi
    return mp


def simulate(group, dose, case, radii):
    seed = 70000+group
    a,b,c = factors(group,1)
    mp = chemistry(case)
    norm = 10. if dose>1000 else 1.
    tab = kinetics("adapted",norm)

    def lookup(request):
        if request!=norm:
            raise ValueError("inconsistent concentration units")
        return tab

    def build(sensor, source, ratio):
        return field(sensor,source,100)

    with patch.object(sr,"tip_speed_params",lambda:mp), patch.object(sr,"tables",lookup), \
         patch.object(sr,"NOMINAL",dict(sr.NOMINAL,k_pi3k=mp.k_pi3k)), \
         patch.object(sr,"PointField",build), correlated(sr,seed,case.motion,paired_cells=8), \
         recruited(sr,seed,case.mode,paired_cells=8,half=case.half,tau=case.tau,capacity=case.capacity):
        return paths(seed,seed,dose,30,radii,a*b*c*case.expression)


def row(group,name,dose,radius,tips):
    validate(tips,radius)
    summary,cells = contacts(tips)
    result = dict(group=group,case=name,dose=dose,radius=radius,**summary,
                  ever=np.mean([x["ever"] for x in cells]),
                  capped_min=np.mean([x["capped_min"] for x in cells]))
    for year in (2019,2024):
        metrics = observe(tips,year,"primary",group)
        result.update({k+str(year):v for k,v in metrics.items()})
    return result


def panel(job):
    group,prefix,variants,wide = job
    rows,starts = [],{}
    for name,case in variants.items():
        for dose in ((100,*DOSES) if name in wide else DOSES):
            radii = RADII if name in wide and dose in (100,10000) else (40,)
            for r,tips in zip(radii,simulate(group,dose,case,radii),strict=True):
                np.testing.assert_array_equal(tips[0],starts.setdefault(r,tips[0].copy()))
                rows.append(row(group,name,dose,r,tips))
    save(f"{prefix}_{group}.csv",rows)
    print(group,len(rows),flush=True)


def batch(workers,groups,variants,wide,prefix):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(panel,[(g,prefix,variants,wide) for g in groups]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--groups",type=int,nargs="+",default=GROUPS)
    args = p.parse_args()
    batch(args.workers,args.groups,{**PANEL,**CONTROLS},WIDE,"focal")

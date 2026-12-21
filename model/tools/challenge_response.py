"""Six-arm sensitivity to extension capacity, motion noise and cue averaging.

This exploratory panel does not alter existing presets or impose a target trend.
The two halves of the virtual population are kept separate for selection and scoring.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from itertools import product
from unittest.mock import patch
import numpy as np

from hierarchy_focal import BASE, factors, paths
from hierarchy_analysis import score, observed_2019
import screen_receptor

OUT = BASE / "results/response_challenge"
SPEEDS = (3.,4.5,6.,9.)
TAUS = (0,10,30)
DOSES = (1000,3000,10000)
GROUPS = tuple(range(201,217))


def save(name, rows):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open("w",encoding="utf8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def panel(group, motion_sd=3.):
    # One preparation per virtual animal, identical draws across conditions.
    seed = 70000+group
    a,b,c = factors(group,1)
    expression = a*b*c
    rows = []
    starts = {}
    for speed,tau,dose in product(SPEEDS,TAUS,DOSES):
        radii = (40,60) if dose==10000 else (40,)
        # Scope the preset override to this single-process call. No changes to
        # the published solver or the original hierarchy's cache fingerprint.
        # Initial arm lengths still use the identical 3 µm spread. This
        # override changes the fluctuation term and its angular noise bound.
        preset = partial(screen_receptor.projected_params,v_ext_max=speed,
                         ell_sd=(motion_sd,3.,1.5))
        with patch.object(screen_receptor,"projected_params",preset):
            tracks = paths(seed,seed,dose,tau,radii,expression)
        for radius,tips in zip(radii,tracks,strict=True):
            np.testing.assert_array_equal(tips[0],starts.setdefault(radius,tips[0].copy()))
            m,_,_ = score(tips,dict(radius=radius),expression)
            full,early = [observed_2019(tips,stop) for stop in (False,True)]
            rows.append(dict(group=group,split="select" if group<209 else "evaluate",
                 seed=seed,dose=dose,radius=radius,v_ext=speed,tau=tau,
                 radial19=full["radial"],path19=full["path"],
                 radial19_stop=early["radial"],path19_stop=early["path"],
                 radial24=m["three_radial"],path24=m["three_path"],eligible24=m["eligible3"],
                 max_initial_radius=np.linalg.norm(tips[0],axis=-1).max(),
                 late=m["late"],peak_full=m["peak_full"],late_full=m["late_full"]))
    if not all(np.isfinite(v) for row in rows for k,v in row.items() if k!="split"):
        raise ValueError("Missing observations require reporting before scoring.")
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--motion-sd",type=int,choices=(1,3,5),default=3)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for batch in pool.map(partial(panel,motion_sd=args.motion_sd),GROUPS):
            rows.extend(batch)
            print(len(rows),"runs",flush=True)
    save("runs.csv" if args.motion_sd==3 else f"runs_sd{args.motion_sd}.csv",rows)

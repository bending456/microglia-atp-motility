"""Paired 30 minute focal trajectories for the exposure study."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from unittest.mock import patch
from functools import partial
import numpy as np
from turnover_focal import GROUPS, RADII, sr, paths, factors, params, kinetics
from hierarchy_analysis import contacts, validate
from exposure_field import field, profile, CACHE, OUT, DOSES, SCALES, save
from exposure_motion import MOTION, correlated


def simulate(group,dose,scale,motion,radii):
    seed = 70000+group
    a,b,c = factors(group,1)
    norm = 10. if dose>1000 else 1.
    tab = kinetics("adapted",norm)
    def lookup(request):
        if request!=norm:
            raise ValueError("inconsistent concentration units")
        return tab
    def build(sensor,source,ratio):
        return field(sensor,source,scale)
    with patch.object(sr,"tip_speed_params",partial(params,"adapted")), \
         patch.object(sr,"tables",lookup),patch.object(sr,"PointField",build), \
         correlated(sr,seed,motion,paired_cells=8):
        return paths(seed,seed,dose,30,radii,a*b*c)


def design():
    for scale in SCALES:
        for motion in MOTION:
            for dose in DOSES:
                if dose==100 and motion!="ou1":
                    continue
                if dose in (100,10000) and motion=="ou1":
                    radii = RADII
                elif dose==10000:
                    radii = (40,60)
                else:
                    radii = (40,)
                yield dose,scale,motion,radii


def filename(group):
    return CACHE/f"exposure_{group}.npz"


def panel(group):
    starts,tracks,rows = {},{},[]
    for dose,scale,motion,radii in design():
        batch = simulate(group,dose,scale,motion,radii)
        for radius,tips in zip(radii,batch,strict=True):
            np.testing.assert_array_equal(tips[0],starts.setdefault(radius,tips[0].copy()))
            validate(tips,radius)
            if radius==40 and dose>=1000:
                tracks[f"t{dose}_{scale}_{motion}"] = tips.copy()
            summary,cells = contacts(tips)
            rows.append(dict(group=group,seed=70000+group,scale=scale,motion=motion,
                             dose=dose,radius=radius,**summary,
                             ever=np.mean([x["ever"] for x in cells]),
                             capped_min=np.mean([x["capped_min"] for x in cells])))
    CACHE.mkdir(parents=True,exist_ok=True)
    np.savez(filename(group),group=group,**tracks)
    save(f"contacts_{group}.csv",rows)
    print(group,len(rows),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--groups",type=int,nargs="+",default=GROUPS)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(panel,args.groups))

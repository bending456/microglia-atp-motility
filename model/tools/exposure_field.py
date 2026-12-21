"""Exposure-dependent focal inputs. Cache only the sampled part of the radial field."""
import csv
import hashlib
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
from turnover_field import ROOT, Profile, Radial, solve

OUT = ROOT/"results/exposure"
CACHE = Path(os.environ.get("LOCALAPPDATA",Path.home()))/"MicrogliaModels"/"exposure-v1"
FIT = (0.0557989626448314,0.09904755613722294)
SCALES = (1,10,100)
DOSES = (100,1000,3000,10000)
OUTER = 1601.


def save(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/name).open("w",encoding="utf8",newline="") as stream:
        w = csv.DictWriter(stream,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@lru_cache(None)
def version():
    h = hashlib.sha256(str((FIT,OUTER)).encode())
    for f in ("turnover_field.py","exposure_field.py"):
        h.update((ROOT/"tools"/f).read_bytes().replace(b"\r\n",b"\n"))
    return h.hexdigest()[:16]


def path(dose,scale):
    return CACHE/f"{version()}_{dose}_{scale}.npz"


def generate(dose,scale):
    p = solve(dose,enzyme=scale,outer=OUTER,capacities=FIT)
    CACHE.mkdir(parents=True,exist_ok=True)
    # Source radii sampled by tips, flanking probes or the display grid are <250 µm.
    keep = p.radii<252.
    np.savez(path(dose,scale),r=p.radii[keep],a=p.atp[:,keep],b=p.adp[:,keep],
             dose=dose,scale=scale,fit=FIT)
    return p


@lru_cache(None)
def profile(dose,scale):
    if not path(dose,scale).exists():
        generate(dose,scale)
    with np.load(path(dose,scale),allow_pickle=False) as d:
        np.testing.assert_array_equal(d["fit"],FIT)
        if int(d["dose"])!=dose or int(d["scale"])!=scale:
            raise ValueError("incorrect focal cache")
        p = Profile(d["r"],d["a"],d["b"],{})
    if not np.isfinite(p.atp+p.adp).all() or min(p.atp.min(),p.adp.min())<0.:
        raise ArithmeticError("nonphysical field")
    if max(p.atp.max(),(p.adp+.01*p.atp).max())>dose+1.e-7:
        raise ArithmeticError("lookup overflow")
    return p


def field(sensor,dose,scale):
    return Radial(sensor,dose,"exposure",solution=profile(dose,scale))


def audit():
    rows,mass = [],[]
    for scale in SCALES:
        for dose in DOSES:
            p = generate(dose,scale)
            mass.append(dict(scale=scale,dose=dose,**p.budget))
            for step in (0,2,6,12,60,120,240,360):
                for r in (2,10,25,40,60,90,120):
                    a,b = p.sample(step,r)
                    near,far = [p.sample(step,x) for x in (r-2.5,r+2.5)]
                    ratio = lambda x:(.01*x[0]+x[1])/(2.+.01*x[0]+x[1])
                    rows.append(dict(scale=scale,dose=dose,start_s=step*5,r=r,ATP=a,ADP=b,
                                     ADP_ATP=b/a,stimulus=b+.01*a,patch_delta=ratio(near)-ratio(far)))
            print(scale,dose,flush=True)
    save("mass.csv",mass)
    save("fields.csv",rows)


if __name__=="__main__":
    audit()

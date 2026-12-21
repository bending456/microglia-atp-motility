"""Generate continuous one-hour reaction/diffusion fields. Do not append a repeated 30-minute field."""
from pathlib import Path
import numpy as np
import exposure_field as e
from turnover_field import Profile, Radial
from functools import lru_cache
import argparse
from concurrent.futures import ProcessPoolExecutor

BASE=Path(__file__).resolve().parents[1]/"results/priority60"
D=(10000,1000,3000,100)
def path(dose,scale):
    return BASE/"fields"/f"field_{dose}_{scale}.npz"

def prepare(pair):
    dose,scale=pair
    dest=path(dose,scale)
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        load(dose,scale)
        return
    p=e.solve(dose,enzyme=scale,outer=e.OUTER,capacities=e.FIT,seconds=3600)
    assert len(p.atp)==721 and p.radii[-1]==1601
    keep=p.radii<252
    if e.path(dose,scale).is_file():
        q=e.profile(dose,scale)
        for x,z in [(q.atp,p.atp),(q.adp,p.adp)]:
            np.testing.assert_allclose(x[:360],z[:360,:len(q.radii)],rtol=1e-10,atol=1e-12)
    np.savez(dest,r=p.radii[keep],a=p.atp[:,keep],b=p.adp[:,keep],max_err=p.budget['max_rel_error'],dose=dose,scale=scale)
    print(dest.name,p.budget['max_rel_error'],flush=True)

@lru_cache(None)
def load(dose,scale):
    with np.load(path(dose,scale)) as t:
        assert t["dose"]==dose and t["scale"]==scale and t["max_err"]<1.e-8
        p=Profile(t["r"],t["a"],t["b"],{})
    assert p.atp.shape==p.adp.shape==(721,len(p.radii)) and p.radii[-1]>150
    return p

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--workers',default=2,type=int)
    a.add_argument('--extra',action='store_true')
    args=a.parse_args()
    todo=[(d,100) for d in D]+([(d,s) for d in D[:3] for s in [1,10]] if args.extra else [])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(prepare,todo))


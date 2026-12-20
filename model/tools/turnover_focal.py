"""Paired kinetic and source-field experiments with fixed motion parameters."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from itertools import product
from unittest.mock import patch
import numpy as np
from hierarchy_focal import RADII, factors, paths
from hierarchy_analysis import score, observed_2019
from challenge_response import GROUPS, DOSES
import screen_receptor as sr
from turnover_field import make_field, FIELDS, save, profile
from turnover_rates import params, RATES
from migration_model import build_p2y12


@lru_cache(None)
def kinetics(rate,scale):
    """Called outside override context. Only the P2Y12 propagator changes."""
    fun,tab,w,rest,base = sr.tables(scale)
    ch = build_p2y12(params(rate))
    mat = sr._transition(ch,sr.GRID*scale,.5)
    np.testing.assert_allclose(mat.sum(-1),1.,atol=1e-9,rtol=0.)
    if mat.min() < -1.e-10:
        raise ArithmeticError("negative receptor transition")
    np.testing.assert_allclose(ch.steady_state(0.),build_p2y12(params("reference")).steady_state(0.),
                               atol=1.e-12)
    if rate=="reference":
        np.testing.assert_array_equal(mat,base)
    return fun,tab,w,rest,mat


def simulate(group,mode,rate,dose,radii,sd=3):
    a,b,c = factors(group,1)
    seed = 70000+group
    scale = 10. if dose>1000 else 1.
    tab = kinetics(rate,scale)
    if mode!="fixed":
        p = profile(dose,mode)
        if max(p.atp.max(),(p.adp+.01*p.atp).max())>1000*scale:
            raise ArithmeticError("outside lookup range")
    def lookup(request):
        if request!=scale:
            raise ValueError("inconsistent concentration units")
        return tab
    def field(sensor,source,ratio):
        return make_field(sensor,source,mode)
    mo = partial(sr.projected_params,ell_sd=(float(sd),3.,1.5))
    # All overrides are process-local and scoped to one trajectory batch.
    with patch.object(sr,"tip_speed_params",partial(params,rate)), \
         patch.object(sr,"tables",lookup),patch.object(sr,"PointField",field), \
         patch.object(sr,"projected_params",mo):
        return paths(seed,seed,dose,30,radii,a*b*c)


def cases():
    for mode,rate in product(("fixed",*FIELDS),RATES):
        wide = (mode,rate) in {("fixed","reference"),("bulk","reference"),
                               ("bulk","adapted"),("dilute","adapted")}
        for dose in ((100,*DOSES) if wide else DOSES):
            radii = RADII if wide and dose in (100,10000) else ((40,60) if dose==10000 else (40,))
            yield mode,rate,dose,radii,3
    for mode,rate in [("fixed","reference"),("bulk","reference"),("bulk","adapted")]:
        for dose in DOSES:
            yield mode,rate,dose, RADII if dose==10000 else (40,),1

def summarize(tips,group,mode,rate,dose,radius,sd):
    a,b,c = factors(group,1)
    m = score(tips,dict(radius=radius),a*b*c)[0]
    full,early = [observed_2019(tips,stop) for stop in (False,True)]
    return dict(group=group,split="select" if group<209 else "evaluate",
                seed=70000+group,mode=mode,rate=rate,sd=sd,dose=dose,radius=radius,
                radial19=full["radial"],path19=full["path"],
                radial19_stop=early["radial"],path19_stop=early["path"],
                radial24=m["three_radial"],path24=m["three_path"],eligible24=m["eligible3"],
                **{k:m[k] for k in ("late","peak_full","late_full","ever","arrived","inward",
                                      "capped_min","at_start")})


def panel(group):
    rows = []
    starts = {}
    for mode,rate,dose,radii,sd in cases():
        tracks = simulate(group,mode,rate,dose,radii,sd)
        for radius,tips in zip(radii,tracks,strict=True):
            np.testing.assert_array_equal(tips[0],starts.setdefault(radius,tips[0].copy()))
            rows.append(summarize(tips,group,mode,rate,dose,radius,sd))
    save(f"focal_{group}.csv",rows)
    return group,len(rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--groups",type=int,choices=GROUPS,nargs="+",default=GROUPS)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group,n in pool.map(panel,args.groups):
            print(group,n,flush=True)

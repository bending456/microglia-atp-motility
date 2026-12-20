"""Paired virtual focal preparations. See results/hierarchy/README.md for design."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path
import argparse
import ctypes
import hashlib
import os
import numpy as np
from screen_receptor import RADII, Patches, PatchSensor, positions, series, tables
from time_average import Integrated
from run_receptor import source_id, focal

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "results/hierarchy"
CACHE = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "MicrogliaModels/hierarchy-v1"
CV = (.10, .10, .20)
ANIMALS = 12
RATIO = .30
SEEDS = (421,422,423,424)
DISTANCES = (25,40,60)


def factors(animal, section, cv=CV):
    """Independent mean-one multiplicative effects, shared across repeats and contrasts."""
    def draw(c, level, *indices, size=1):
        if not np.isfinite(c) or c < 0:
            raise ValueError("invalid coefficient of variation")
        var = np.log1p(c*c)
        z = np.random.default_rng([89317, level, *indices]).normal(size=size)
        return np.exp(z*np.sqrt(var)-var/2.)
    return (draw(cv[0], 0, animal)[0], draw(cv[1], 1, animal, section)[0],
            draw(cv[2], 2, animal, section, size=8))


def design():
    for animal in range(1, ANIMALS+1):
        for section in (1, 2):
            for repeat in (1, 2):
                # Keep the original eight cells and angles on both replays.
                first = 5000 + animal*10 + 2*section
                yield animal, section, repeat, first, first+repeat-1


def cases():
    for dose, radii in [(10000, RADII), (100, (40,)), (1000, (40,)), (3000, (40,))]:
        for tau in ((0, 30) if dose==10000 else (30,)):
            for varied in (0,1):
                yield dose, tau, varied, radii


@lru_cache(None)
def version():
    h = hashlib.sha256(source_id().encode())
    for p in ('tools/hierarchy_focal.py','tools/hierarchy_expression.c',
              'tools/arm_signals.c','tools/sensitivity_kernels.c',
              'tools/screen_receptor.py','tools/arm_screen.py','tools/uncertainty_ensemble.py',
              'tools/uncertainty_design.py','tools/tip_screen.py','group_migration/time_average.py'):
        h.update((BASE/p).read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()


@lru_cache(None)
def backend():
    lib = ctypes.CDLL(os.environ['MORPHO_KERNEL'])
    fun = lib.focal_expression
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fun.argtypes = [ctypes.c_int] + [ptr]*9
    fun.restype = ctypes.c_int
    return fun


def paths(seed, initial_seed, dose, tau, radii, expression, *, check=False):
    """Fixed expression acts in Gi activation and the existing redistribution gate."""
    expr = np.asarray(expression, dtype=float)
    if expr.shape != (8,) or np.any(expr<=0) or not np.isfinite(expr).all():
        raise ValueError("expected eight positive expression multipliers")
    expr = np.tile(expr, len(radii))
    old = tables(10. if dose>1000 else 1.)[0]
    fun = backend()
    def advance(n, params, tab, mat, weights, y, *inputs):
        if check:
            ref = y.copy()
            if not np.all(expr==1.) or old(n,params,tab,mat,weights,ref,*inputs):
                raise ValueError("unit-expression check failed")
        status = fun(n,params,tab,mat,weights,y,*inputs,expr)
        if check:
            np.testing.assert_allclose(y,ref,rtol=1e-12,atol=1e-13)
        return status

    track = np.empty((361,8*len(radii),6,2))
    def record(step, tips):
        track[step] = tips - focal.CENTER
    factory = partial(Integrated,tau=tau) if tau else PatchSensor
    list(series(seed,dose,RATIO,Patches(),radii,factory,initial_seed=initial_seed,
                advance=advance,record=record))
    return track.reshape(361,len(radii),8,6,2).swapaxes(0,1)


def validate(tips, radius):
    if tips.shape != (361,8,6,2) or not np.isfinite(tips).all():
        raise ValueError("invalid full trajectory")
    arm = np.linalg.norm(tips-(positions(radius)-focal.CENTER)[:,None,:],axis=-1)
    if arm.min()<2.-1.e-7 or arm.max()>60.000001 or arm.sum(-1).max()>240.000001:
        raise ValueError("length or budget failure")


def target(job):
    return CACHE / f'panel_{version()[:12]}_{job[-1]}.npz'


def run(job):
    animal, section, rep, initial_seed, seed = job
    out = target(job)
    if out.exists():
        with np.load(out,allow_pickle=False) as data:
            if str(data["version"])==version() and np.array_equal(data["design"],job):
                return seed
        raise ValueError("inconsistent cache")
    a, s, c = factors(animal,section)
    batch = {}
    for dose, tau, varied, radii in cases():
        expr = a*s*c if varied else np.ones(8)
        tracks = paths(seed,initial_seed,dose,tau,radii,expr)
        for r,tips in zip(radii,tracks,strict=True):
            validate(tips,r)
            batch[f't{dose}_{tau}_{varied}_{r}'] = tips.copy()
    temp = out.with_suffix(".tmp.npz")
    np.savez(temp,version=version(),design=job,**batch)
    temp.replace(out)
    return seed


def check_unit(seed=421):
    """Check all state updates and compare trajectory endpoints with the prior loop."""
    for dose,tau in ((1000,0),(10000,30)):
        factory = partial(Integrated,tau=tau) if tau else PatchSensor
        ref = next(series(seed,dose,RATIO,Patches(),(40,),factory))
        tips = paths(seed,seed,dose,tau,(40,),np.ones(8),check=True)[0]
        validate(tips,40)
        gap = np.linalg.norm(tips,axis=-1).min(axis=-1)
        count = (gap<=2.).sum(axis=1)
        np.testing.assert_allclose([count.max(),count[-120:].mean(),gap[-120:].mean()],
                                   [ref["peak"],ref["late"],ref["late_gap"]],rtol=1e-12)
    print("Unit expression matches both reference paths",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    if args.check:
        check_unit()
    else:
        CACHE.mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for j,seed in enumerate(pool.map(run,design()),1):
                print(j,seed,flush=True)

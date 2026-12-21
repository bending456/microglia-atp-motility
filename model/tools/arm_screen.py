"""Fast 5 s six-arm screen using the v0.6.1 signal kernel and production mechanics."""
from functools import lru_cache
import ctypes as ct
import os
import numpy as np
from uncertainty_ensemble import setup, prepare, GRID, NOMINAL, PARAMETER_ORDER, run, _transition
from morpho import projected_params, projected_step
from migration_model import tip_speed_params, build_p2y12
from run_focal import CENTER, SOMA


@lru_cache(None)
def kernel():
    import pathlib
    os.environ.setdefault("MORPHO_KERNEL",str(pathlib.Path(os.environ.get('LOCALAPPDATA','.')) /
                          'MicrogliaModels/validation-build/arms.dll'))
    _,tab,weights,rest = setup()
    f=ct.CDLL(os.environ["MORPHO_KERNEL"]).focal_advance
    f.argtypes = [ct.c_int] + [np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')]*8
    f.restype = ct.c_int
    return f,tab,weights,rest


def baseline(radius, seed, ratio=.30, **overrides):
    kernel()
    initial = prepare(False,seed)[0]
    old = initial[:,:2].copy()
    try:
        initial[:,:2] = (SOMA-CENTER)*(radius/40.)
        return run({**NOMINAL,'f_adp':ratio,**overrides},False,seed)[:,:,0]
    finally:
        initial[:,:2] = old


def screen(pairs, ratio=.30, mo=None, mp=None):
    """One 30 min trace per (soma radius, seed) pair, sharing signaling kinetics."""
    f,tab,weights,rest = kernel()
    mp = mp or tip_speed_params()
    mat = _transition(build_p2y12(mp),GRID,.5)
    p = {k:getattr(mp,k,v) for k,v in NOMINAL.items()}
    mo = mo or projected_params(allow_transitions=False,tnf_on=False)
    params = np.array([p[k] for k in PARAMETER_ORDER])
    n = 8*len(pairs)
    states = np.tile(rest,(n,1))
    initial = np.vstack([prepare(False,s)[0] for r,s in pairs])
    noise = np.concatenate([prepare(False,s)[1] for r,s in pairs], axis=1)
    soma = np.vstack([(SOMA-CENTER)*(r/40.) for r,s in pairs])
    l = initial[:,3:9].copy()
    phi = initial[:,9:].copy()
    positions = np.empty((361,n,6,2))
    for step in range(361):
        positions[step] = soma[:,None,:] + l[...,None]*np.stack([np.cos(phi),np.sin(phi)],axis=-1)
        if step==360:
            break
        pts = np.concatenate([soma[:,None,:],positions[step]],axis=1)
        r = np.linalg.norm(pts,axis=2)
        d = np.maximum(r,1.)
        atp = 100.*np.exp(-(d-1.)/200.)/d
        adp = ratio*atp
        scale = -(ratio+mp.atp_rel)*atp*(1./d+.005)/d
        scale = np.where(r>1.,scale,0.)
        smp = dict(A=atp,B=adp,gx=pts[...,0]*scale,gy=pts[...,1]*scale,
                   nx=np.zeros_like(atp),ny=np.zeros_like(atp))
        if f(n,params,tab,mat,weights,states,np.ascontiguousarray(l),atp,adp):
            raise FloatingPointError('signal kernel error')
        pip = np.clip(states[:,44:81:7],0.,None)
        sa = pip/(pip+mo.K_a)
        l,phi = projected_step(l,phi,sa,np.zeros_like(sa),smp,np.array([[mo.ell0[0]]]),
                               np.array([[mo.ell_sd[0]]]),mo.ell_max[0],mo,mp,5.,
                               noise[step,:,:6],noise[step,:,6:12])
    return positions.reshape(361,len(pairs),8,6,2).swapaxes(0,1)

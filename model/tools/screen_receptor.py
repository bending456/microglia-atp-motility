"""Fixed-site receptor sensitivity panels using the prior 5 s focal kernel.

Only the channel tables are indexed in scaled dose units. Geometry, sample
counts and ligand inputs to the patch sensor are always in physical units.
"""
from functools import lru_cache
import numpy as np
from run_receptor import (OUT, Patches, PatchSensor, PointField, RADII, SEEDS, DOSES,
                          tip_speed_params, projected_params, positions)
from arm_screen import kernel, prepare, GRID, PARAMETER_ORDER, NOMINAL, _transition
from morpho import projected_step, load_default
from stress_mechanics import save


@lru_cache(None)
def tables(scale):
    # The C kernel tabulates log dose from 1e-12 through 1e3. For the mM
    # challenge scale both the lookup coordinates and their stored matrices.
    fun,tab,w,rest=kernel()
    mp=tip_speed_params()
    c=load_default(mp)
    if scale!=1.:
        tab=np.hstack([_transition(ch,GRID*scale,.5).reshape(len(GRID),-1)
                       for ch in (c.m4,c.m7,c.my)])
    mat=_transition(c.m12,GRID*scale,.5)
    return fun,tab,w,rest,mat


def series(seed,dose,ratio,cfg,radii=RADII,sensor_factory=PatchSensor,*,
           initial_seed=None,advance=None,record=None):
    """Optional callbacks isolate validation runs from the default signal kernel.

    The initial seed may be held fixed over independent draws of sensing and
    motion noise. record receives absolute tip positions before each advance.
    """
    mp=tip_speed_params()
    mo=projected_params(w_rep=2.,allow_transitions=False,tnf_on=False)
    params=np.array([NOMINAL[k] for k in PARAMETER_ORDER])
    scale=10. if dose>1000. else 1.
    assert 0<dose<=1000.*scale and 0<=ratio<=.5 and mp.atp_rel==.01
    fun,tab,w,rest,mat=tables(scale)
    if advance is not None:
        fun=advance
    soma=np.vstack([positions(r) for r in radii])
    n=len(soma)
    y=np.tile(rest,(n,1))
    initial,noise,*_=prepare(False,seed)
    if initial_seed is not None:
        initial=prepare(False,initial_seed)[0]
    length=np.tile(initial[:,3:9],(len(radii),1))
    phi=np.tile(initial[:,9:],(len(radii),1))
    fields=[PointField(sensor_factory(mp,mo,seed,cfg=cfg),dose,ratio) for r in radii]
    counts=np.empty((361,len(radii)),dtype=int)
    gaps=np.empty_like(counts,dtype=float)
    for step in range(361):
        tips=soma[:,None,:]+length[...,None]*np.stack((np.cos(phi),np.sin(phi)),-1)
        if record is not None:
            record(step,tips)
        near=np.linalg.norm(tips-[120.,120.],axis=-1).min(axis=1).reshape(-1,8)
        counts[step]=(near<=2.).sum(axis=1)
        gaps[step]=near.mean(axis=1)
        if step==360:
            break
        pts=np.concatenate([soma[:,None,:],tips],1).reshape(-1,56,2)
        samples=[field.sample_all(p,mp.atp_rel) for p,field in zip(pts,fields,strict=True)]
        smp={key:np.vstack([s[key] for s in samples]).reshape(n,7) for key in samples[0]}
        if fun(n,params,tab,mat,w,y,np.ascontiguousarray(length),smp['A']/scale,smp['B']/scale):
            raise FloatingPointError('Invalid signaling state')
        pip=np.maximum(y[:,44:81:7],0.)
        draws=np.tile(noise[step,:,:12],(len(radii),1))
        length,phi=projected_step(length,phi,pip/(pip+mo.K_a),np.zeros_like(pip),smp,
                                  np.array([[mo.ell0[0]]]),np.array([[mo.ell_sd[0]]]),
                                  mo.ell_max[0],mo,mp,5.,draws[:,:6],draws[:,6:])
    for j,r in enumerate(radii):
        late=counts[-120:,j]
        yield dict(seed=seed,radius=r,dose=dose,ratio=ratio,samples=cfg.samples or 'mean',
                   span=cfg.span,floor=cfg.floor,peak=counts[:,j].max(),end=counts[-1,j],
                   late=late.mean(),late_full=(late==8).mean(),late_gap=gaps[-120:,j].mean())


def panels():
    for d in DOSES:
        yield 'main',d,.30,Patches(),range(1,14)
    for a in (.18,.50):
        yield 'adp',100,a,Patches(),range(4,14)
    for n in (128,512,8192,None):
        yield 'samples',100,.30,Patches(samples=n),range(1,14)
    for n in (128,512,8192,None):
        yield 'samples',10000,.30,Patches(samples=n),range(1,14)
    for span in (2.5,7.5):
        yield 'span',100,.30,Patches(span=span),range(4,14)
    for floor in (.001,.1):
        yield 'floor',10000,.30,Patches(floor=floor),range(4,14)


if __name__=='__main__':
    rows=[]
    for label,d,a,c,seeds in panels():
        chunk=[dict(panel=label,**r) for seed in seeds for r in series(seed,d,a,c)]
        rows.extend(chunk)
        print(label,d,a,c,len(chunk),sum(r['peak']==8 for r in chunk),
              round(np.mean([r['late'] for r in chunk]),3),flush=True)
        save(OUT/'screen.csv',rows)

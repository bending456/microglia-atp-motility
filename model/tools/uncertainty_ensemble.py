"""Global sensitivity in the 2D focal assay and a conditional wall-field replay.

The replay holds extracellular histories fixed. Cells still move, sense ligand
at their current positions and change state. Never treat this as the coupled
model. Use uncertainty_wall.py for the independent live-field stress set.
"""
import argparse
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import sys
import time
import numpy as np
from uncertainty_design import design, NOMINAL, PARAMS, ROOT, SEED, mig, save
from uncertainty_wall import CHECKS, BASE
from morpho import MorphoCells, MorphParams, load_default
from migration_model import build_p2y12
from tip_screen import _transition
import run_focal as focal

CAL=ROOT/'results/calibration'
GRID=np.r_[0.,np.logspace(-12.,3.,2047)]
STEPS=2160
FOCAL=360
PARAMETER_ORDER=('sensing_power sensing_half expression_power koff des kGi k_pi3k p_noise '
                 'v_proc_max K_pol f_adp L_tip v_ext_max kappa_phi sig_phi K_a Ltot_fac tau_ell '
                 'e12_A eA_A K_A2A w_rep kappa v_ret_max V73 k_ado Vbg_adp').split()
assert list(PARAMS)==PARAMETER_ORDER


@lru_cache(None)
def setup():
    default=Path(os.environ.get('LOCALAPPDATA','.'))/'MicrogliaModels/validation-build/sensitivity.dll'
    dll=ct.CDLL(os.environ.get('MORPHO_KERNEL',str(default)))
    fun=dll.simulate
    arg=np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    fun.argtypes=[ct.c_int]*3+[arg]*10
    fun.restype=ct.c_int
    c=load_default(mig(NOMINAL))
    mc=MorphoCells(c,MorphParams())
    table=np.hstack([_transition(ch,GRID,.5).reshape(len(GRID),-1) for ch in (c.m4,c.m7,c.my)])
    weights=np.r_[mc.w4,mc.w7,mc.g7,c.J_pmleak]
    assert len(weights)==35 and len(mc.y_rest)==88 and table.shape==(2048,260)
    return fun,table,weights,mc.y_rest


@lru_cache(None)
def prepare(wall,seed):
    rng=np.random.default_rng(seed)
    if wall:
        path=BASE if seed==2 else CAL/'spatial/repulsion'/f'calibrated_seed{seed}.npz'
        with np.load(path) as d:
            soma=d['soma'][0]
            field=np.empty((91,121,81,8))
            np.testing.assert_array_equal(d['field_t'],np.arange(91)*120.)
            for i,k in enumerate('ABNT'):
                field[...,i]=d['field_'+k]
            for i,a in [(4,field[...,1]+.01*field[...,0]),(6,field[...,2])]:
                field[...,i],field[...,i+1]=np.gradient(a,5.,axis=(1,2))
            obst=d['obst']
            assert obst.shape==(60,3)
        rng.uniform(-.35,.35,soma.shape)
        l,sd,n,steps=5.,1.5,40,STEPS
    else:
        field=obst=np.zeros(1)
        l,sd,n,steps=25.,3.,8,FOCAL
        soma=focal.SOMA-focal.CENTER
    initial=np.empty((n,15))
    initial[:,:2]=soma
    initial[:,3:9]=np.maximum(l+sd*rng.standard_normal((n,6)),2.)
    initial[:,9:]=rng.uniform(0.,2*np.pi,(n,1))+2*np.pi*np.arange(6)/6+.3*rng.standard_normal((n,6))
    initial[:,2]=rng.uniform(0.,2*np.pi,n)
    noise=np.zeros((steps,n,21))
    # Keep collision noise on its own stream. This prevents one additional
    # collision from changing random walks and phenotypes of all other cells.
    if wall:
        noise[:,:,15:]=np.random.default_rng(673+seed).random((steps,n,6))
    for row in noise:
        if wall:
            row[:,13:15]=rng.random((2,n)).T
        row[:,:6]=rng.standard_normal((n,6))
        row[:,6:12]=rng.standard_normal((n,6))
        row[:,12]=rng.standard_normal(n)
    return initial,noise,field,np.ascontiguousarray(obst,dtype=float)


def run(p,wall,seed,T=None):
    fun,table,weights,rest=setup()
    initial,noise,field,obst=prepare(wall,seed)
    steps=T or len(noise)
    result=np.zeros((steps,len(initial),3))
    params=np.array([p[key] for key in PARAMETER_ORDER],dtype=float)
    table12=_transition(build_p2y12(mig(p)),GRID,.5)
    if fun(wall,len(initial),steps,params,table,table12,weights,rest,initial,noise,field,obst,result):
        raise FloatingPointError('kernel error')
    if not (np.isfinite(result).all() and result[:,:,2].min()>0):
        raise FloatingPointError('non-finite trajectories')
    return result


def metrics(a,wall,seed):
    x=a[:,:,0]
    if not wall:
        count=(x<=2).sum(1)
        return dict(peak=count.max(),late=count[-120:].mean(),end=count[-1],
                    nearest=x[-120:].mean(),full=int(count.max()==8),six=int(count.max()>=6))
    start=prepare(wall,seed)[0][:,0]
    out={}
    for group,mask in [('all',start>=0),('middle',(start>=100)&(start<250))]:
        for t in (60,180):
            d=x[t*12-1,mask]
            out[f'progress_{group}_{t}']=d.mean()
            out[f'away_{group}_{t}']=(d<0).sum()
            out[f'CI_{group}_{t}']=a[:12*t,mask,1].mean()
    return out


def simulate(params, name, wall, seeds):
    start=time.perf_counter()
    rows=[]
    for i,p in enumerate(params):
        for s in seeds:
            result=run(p,wall,s)
            rows.append(dict(id=i,seed=s,**p,**metrics(result,wall,s)))
        if i==0 or (i+1)%32==0:
            print(name,i+1,round(time.perf_counter()-start,1),'s',flush=True)
            save(name,rows)
    save(name,rows)


def checks():
    with np.load(CAL/'focal/focal_traces.npz') as d:
        rows=[]
        for s in (1,2,3):
            y=run(NOMINAL,False,s)
            truth=d['nearest_um'][0,s-1,1:]
            rows.append(checkrow(y,truth,s,'nominal'))
    save('focal_checks',rows)
    for s in (1,2,3):
        start=time.perf_counter()
        print(s,metrics(run(NOMINAL,True,s),True,s),'s',time.perf_counter()-start,flush=True)


def checkrow(y,truth,seed,case):
    diff=np.abs(y[:,:,0]-truth)
    m=metrics(y,False,seed)
    ref=(truth<=2).sum(axis=1)
    row=dict(case=case,seed=seed,mae_um=diff.mean(),max_error_um=diff.max(),
             BDF_peak=ref.max(),fast_peak=m['peak'],BDF_late=ref[-120:].mean(),fast_late=m['late'])
    print(row,flush=True)
    return row


def extra_checks():
    from morpho import simulate_morpho
    from uncertainty_design import morph,read
    rows=[row for row in read('focal_checks') if row['case']=='nominal']
    for i,p in enumerate(CHECKS[:4]):
        s=2
        fld=focal.FocalField(False)
        orig=focal.ADP_RATIO
        try:
            focal.ADP_RATIO=p['f_adp']
            data=simulate_morpho(n_cells=8,T=1800.,dt=5.,seed=s,mp=mig(p),tp=focal.TISSUE,
                                 mo=morph(p,False),save_every=5.,field_every=1800.,
                                 field=fld,initial_soma=focal.SOMA,fast_jacobian=True)
        finally:
            focal.ADP_RATIO=orig
        truth=np.linalg.norm(data['tips'][1:]-focal.CENTER,axis=-1).min(axis=-1)
        rows.append(checkrow(run(p,False,s),truth,s,'coupled_'+str(i)))
    save('focal_checks',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['checks','extra','focal','wall','repeat'])
    stage=parser.parse_args().stage
    if stage=='checks':
        checks()
    elif stage=='extra':
        extra_checks()
    elif stage=='focal':
        simulate(CHECKS,'focal_coupled',False,[1,2,3])
        simulate(design(512),'focal',False,[1,2,3])
        simulate(design(256,SEED+1,.5),'focal_narrow',False,[1,2,3])
    elif stage=='wall':
        simulate(CHECKS,'replay_coupled',True,[2])
        simulate(design(512),'replay',True,[2])
    elif stage=='repeat':
        simulate(design(512)[:256],'replay_repeat',True,[1,3])
        simulate(design(256,SEED+1,.5),'replay_narrow',True,[2])

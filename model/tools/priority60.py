"""Paired priority ablation, with one uninterrupted 60 min focal run per condition."""
import argparse
from dataclasses import fields, replace, asdict
from functools import lru_cache
import json
import os
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from unittest.mock import patch
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import mech_batch as m
from mech_batch import f, pm, BlockRandom, Clear, motion, streams, CANDIDATES, signal_change
import uncertainty_ensemble as u
from priority60_fields import BASE,D,Radial,load
from clear_audit_kernel import compiled
from kinematics_motion import leader

RADII=(25,40,50,55,60)
GROUPS=tuple(range(245,253))
THREE=('pause11','spare11','slow10')
PRIMARY=THREE+('rise11','sensing22')
STEPS=720

def setting(name,mode):
    """One full removal, one bypass-only removal, otherwise the original motor."""
    spec=CANDIDATES[name]
    c=spec.motor
    if mode=='off':
        # Profile is neither Reserve nor Focus. The original nonleader rates apply to all tips.
        plain=pm.Profile(**{field.name:getattr(c,field.name) for field in fields(pm.Profile)})
        plain=replace(plain,basal=c.follower,motor=replace(c.motor,priority=False))
        return replace(spec,motor=plain,kind='slow' if spec.kind=='spare' else spec.kind)
    if mode=='switch':
        assert c.motor.noise0==c.motor.noise1==1.
        return replace(spec,motor=replace(c,motor=replace(c.motor,priority=False)))
    assert mode in ('on','gate','reach','bdf','enzyme1','enzyme10')
    return spec

@lru_cache(None)
def initial(g):
    seed=70000+g
    base,noise,*_=u.prepare(False,seed)
    with patch.object(u,'FOCAL',STEPS):
        pose,draws,*_=u.prepare.__wrapped__(False,seed)
    np.testing.assert_array_equal(base,pose)
    np.testing.assert_array_equal(noise,draws[:len(noise)])
    a,b,c=f.factors(g,1)
    return pose,draws[:,:,:12],a*b*c

def simulate(name,mode,dose,radii,groups=GROUPS):
    keys=[(g,r) for g in groups for r in radii]
    spec=setting(name,mode)
    seeds=[70000+g for g,r in keys]
    soma=np.vstack([f.positions(r) for g,r in keys])
    n=len(soma)
    mp=f.params('adapted')
    mo=f.projected_params(w_rep=2.,allow_transitions=False,tnf_on=False,ell_min=5.,tau_expr=np.inf)
    pose,noise,expr=zip(*(initial(g) for g,r in keys))
    start=np.vstack(pose)
    draws=np.concatenate(noise,axis=1)
    signal=(f.bdf_signal if mode=='bdf' else f.fast_signal)(mp,mo,np.concatenate(expr),dose)
    geom=Clear(8)
    phi=start[:,9:]
    ell=geom.start(soma,np.maximum(start[:,3:9],5.),phi)
    l0,sd=np.array([[mo.ell0[0]]]),np.array([[mo.ell_sd[0]]])
    lmax=75. if mode=='reach' else mo.ell_max[0]
    budget=mo.K*mo.ell0[0]*mo.Ltot_fac
    sensor=f.Integrated(mp,mo,seeds[0],tau=30.)
    sensor.rng=[BlockRandom([np.random.default_rng([811,s,i]) for s in seeds]) for i in (0,1)]
    scale=int(mode[6:]) if mode.startswith('enzyme') else 100
    sol=load(dose or 100,scale)
    if dose==0:
        from turnover_field import Profile
        sol=Profile(sol.radii,np.zeros_like(sol.atp),np.zeros_like(sol.adp),{})
    field=Radial(sensor,dose,'priority60',solution=sol)
    tracks=np.empty((STEPS+1,n,6,2))
    # Store sufficient summaries without keeping the entire field in memory per trajectory.
    gate=np.empty((STEPS,n))
    adp=np.empty((STEPS,n))
    bcap=np.vstack([f.limits(s,spec.motor,8) for s in seeds])
    caps=np.empty((STEPS,n,6))
    flags=[]
    ranks=np.full((STEPS,n),-1,np.int8)
    smooth=None
    with streams(seeds),motion(f.sr,seeds[0],spec.motor,spec=spec,trace=flags), \
         f.correlated(f.sr,seeds[0],spec.motor.motor.memory):
        for i in range(STEPS+1):
            old=f.offset(ell,phi)
            tips=soma[:,None,:]+old
            tracks[i]=tips-f.focal.CENTER
            if i==STEPS: break
            pts=np.concatenate([soma[:,None],tips],axis=1).reshape(-1,2)
            smp={k:v.reshape(n,7) for k,v in field.sample_all(pts,mp.atp_rel).items()}
            idx=np.argmin((tracks[i]**2).sum(axis=-1),axis=-1)
            adp[i]=smp["B"][np.arange(n),1+idx]
            lig=smp['B']+mp.atp_rel*smp['A']
            smooth=lig.copy() if smooth is None else smooth+(-np.expm1(-5/30))*(lig-smooth)
            mask=leader(smooth)
            ranks[i]=np.where(mask.any(1),mask.argmax(1),-1)
            a=smp['A'][:,:1]
            q=a*a/(a*a+spec.motor.motor.half**2)
            b=spec.motor.basal
            if isinstance(spec.motor,pm.Reserve): b=np.where(mask,b,spec.motor.follower)
            caps[i]=bcap*(b+(1-b)*q)
            sa,sr=signal(ell,smp)
            if mode=='gate': sa=np.full_like(sa,.6)
            gate[i]=sa.mean(axis=-1)
            target,angle=f.sr.projected_step(ell,phi,sa,sr,smp,l0,sd,lmax,
                                   mo,mp,5.,draws[i,:,:6],draws[i,:,6:])
            _,ell,phi=geom.advance(soma,old,soma,target,angle,budget,lmax=lmax)
            if (ell>lmax+1.e-7).any() or (ell.sum(1)>budget+1e-7).any():
                raise ValueError('length bound exceeded')
            if mode=='bdf' and (i+1)%60==0: print('reference',name,i+1,flush=True)
    def split(x):
        x=np.asarray(x)
        return x.reshape(len(x),len(keys),8,*x.shape[2:]).swapaxes(0,1)
    return {k:split(v) for k,v in dict(tips=tracks,enabled=flags,gate=gate,adp=adp,ranks=ranks,caps=caps).items()}

def jobs(stage):
    if stage=='main':
        for d in D:
            for kind in ['on','off']:
                for name in PRIMARY:
                    yield name,kind,d,RADII
    elif stage=='control':
        for name in THREE:
            yield name,'switch',10000,RADII
            yield name,'reach',10000,(60,)
            for mode in ('enzyme1','enzyme10','gate'):
                yield name,mode,10000,(40,60)
        for name in ['slow11','spare10']:
            yield name,'on',10000,(60,)
    elif stage=='negative':
        # All declining profiles have q=0 and no leader without ligand.
        for mode in ['on','off']:
            yield 'pause11',mode,0,RADII
        yield 'slow11','off',10000,(60,)
    elif stage=='enzyme':
        for name in THREE:
            for mode in ['enzyme1','enzyme10']:
                for dose in (1000,3000):
                    yield name,mode,dose,(40,)
    elif stage=='reference':
        for name in THREE:
            yield name,'bdf',10000,(60,)

AUDIT=None
CLEAN=None
def run(job):
    global AUDIT,CLEAN
    name,mode,dose,radii=job
    label=f"{name}_{mode}_{dose}"
    path=BASE/"tracks"/(label+'.npz')
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.is_file():
        with np.load(path) as prior:
            assert tuple(prior['radii'])==radii and tuple(prior['groups'])==GROUPS
        return
    tic=perf_counter()
    if AUDIT is None:
        CLEAN=ExitStack()
        AUDIT=CLEAN.enter_context(compiled())
        import atexit
        atexit.register(CLEAN.close)
    spec=setting(name,mode)
    with signal_change(spec):
        x=simulate(name,mode,dose,radii)
    caps=x.pop('caps')
    report=[]
    for j,g in enumerate(GROUPS):
        sub="matched" if name in ['slow11','spare10'] else 'distance'
        src=BASE.parent/'mechanism'/sub/f'{name}_{g}.npz'
        for k,r in enumerate(radii):
            i=j*len(radii)+k
            t=x['tips'][i]
            flags=x['enabled'][i]
            delta=None
            if dose and mode=='on' and r in (25,40,60):
                with np.load(src,allow_pickle=False) as z:
                    before=z[f't{dose}_{r}']
                delta=float(abs(t[:361]-before).max())
                if delta>1.e-8: raise RuntimeError((label,g,r,'30-minute history changed',delta))
            body=f.positions(r)-f.focal.CENTER
            audit=AUDIT(body,t)
            if any(v for a,v in audit.items() if a.endswith(('_frames','_intervals'))):
                raise ValueError((label,g,r,audit))
            v=np.linalg.norm(np.diff(t,axis=0),axis=-1)*12.
            if (v-caps[i]).max()>1.e-7 or v[~flags].max(initial=0)>1.e-7:
                raise ValueError((label,g,r,'speed or paused step violation'))
            dist=np.linalg.norm(t[:-1],axis=-1).min(-1)
            before=~np.logical_or.accumulate(dist<=2.,axis=0)
            adp=x['adp'][i][before]
            if not np.isfinite(adp).all() or not len(adp) or (dose and adp.min()<=0) or (not dose and adp.max()!=0):raise ValueError('ADP exposure')
            report.append(dict(key=name,mode=mode,dose=dose,group=g,radius=r,old_max_abs=delta,
                min_adp=float(adp.min()),vmax=float(v.max()),cap_excess=float((v-caps[i]).max()),
                shortest=float(audit['shortest_um']),geometry_violations=0))
    final=path.with_suffix('.partial.npz')
    np.savez_compressed(final,**x,groups=GROUPS,radii=radii,source_uM=dose,name=name,mode=mode,
                        settings=json.dumps(asdict(spec)),verification=json.dumps(report))
    final.replace(path)
    print('done',label,len(report),'runs, s',round(perf_counter()-tic,2),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('stages',nargs='+',choices=['main','reference','control','negative','enzyme'])
    a.add_argument('--workers',type=int,default=3)
    a.add_argument('--first',action='store_true')
    args=a.parse_args()
    todo=[j for stage in args.stages for j in jobs(stage)]
    if args.first:todo=todo[:1]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        done=[pool.submit(run,job) for job in todo]
        for p in as_completed(done):p.result()




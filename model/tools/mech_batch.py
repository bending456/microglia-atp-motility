"""Vectorized confirmation. Split RNG streams and geometry into exact eight-cell blocks."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
from unittest.mock import patch
from contextlib import contextmanager
import argparse
import json
from time import perf_counter
import numpy as np
import clear_focal as f
from clear_geometry import Clear
from clear_audit_kernel import compiled
import physical_motor as pm
from mech_design import OUT,TEST,DOSES,CANDIDATES,signal_change,motion
from mech_runs import run_one,using


class BlockRandom:
    def __init__(self,generators):
        self.gens=generators

    def binomial(self,n,p):
        return np.concatenate([rng.binomial(n,block) for rng,block in
                              zip(self.gens,p.reshape(-1,8,*p.shape[1:]),strict=True)])

    def random(self,shape):
        assert shape==(8*len(self.gens),6)
        return np.vstack([r.random((8,6)) for r in self.gens])

    def standard_normal(self,shape):
        assert shape==(2,8*len(self.gens),6)
        return np.concatenate([r.standard_normal((2,8,6)) for r in self.gens],axis=1)


@contextmanager
def streams(seeds):
    """Only the motor activity and OU draws are intercepted inside this process."""
    original=np.random.default_rng
    def factory(key=None):
        if isinstance(key,list) and len(key)==2 and key[0] in (984723,492071):
            return BlockRandom([original([key[0],s]) for s in seeds])
        return original(key)
    def limits(_,case,n):
        assert n==8*len(seeds)
        return np.vstack([f.limits(s,case,8) for s in seeds])
    with patch.object(pm,'limits',limits),patch.object(np.random,'default_rng',factory):
        yield


@lru_cache(maxsize=32)
def initial(g):
    a,b,c=f.factors(g,1)
    pose,noise,*_=f.sr.prepare(False,70000+g)
    return pose,noise[:360,:,:12],a*b*c


def batch(spec,keys,dose):
    with signal_change(spec):
        return _batch(spec,keys,dose)


def _batch(spec,keys,dose):
    seeds=[70000+g for g,r in keys]
    soma=np.vstack([f.positions(r) for g,r in keys])
    mp=f.params('adapted')
    mo=f.projected_params(w_rep=2.,allow_transitions=False,tnf_on=False,ell_min=5.,tau_expr=np.inf)
    n=len(soma)
    pose,noise,expr=zip(*(initial(g) for g,r in keys))
    start=np.vstack(pose)
    draws=np.concatenate(noise,axis=1)
    signal=f.fast_signal(mp,mo,np.concatenate(expr),dose)
    geom=Clear(8)
    phi=start[:,9:]
    ell=geom.start(soma,np.maximum(start[:,3:9],5.),phi)
    l0,sd=np.array([[mo.ell0[0]]]),np.array([[mo.ell_sd[0]]])
    lmax,budget=mo.ell_max[0],mo.K*mo.ell0[0]*mo.Ltot_fac
    sensor=f.Integrated(mp,mo,seeds[0],tau=30.)
    sensor.rng=[BlockRandom([np.random.default_rng([811,s,i]) for s in seeds]) for i in (0,1)]
    field=f.field(sensor,dose,f.SCALE)
    tracks=np.empty((361,n,6,2))
    changed=np.empty((360,n,6),bool)
    exposures=np.empty((360,n,7,2))
    flags=[]
    with streams(seeds),motion(f.sr,seeds[0],spec.motor,spec=spec,trace=flags), \
         f.correlated(f.sr,seeds[0],spec.motor.motor.memory):
        for i in range(361):
            old=f.offset(ell,phi)
            tips=soma[:,None,:]+old
            tracks[i]=tips-f.focal.CENTER
            if i==360: break
            pts=np.concatenate([soma[:,None],tips],axis=1).reshape(-1,2)
            smp={k:v.reshape(n,7) for k,v in field.sample_all(pts,mp.atp_rel).items()}
            exposures[i]=np.stack([smp['A'],smp['B']],axis=-1)
            sa,sr=signal(ell,smp)
            target,angle=f.sr.projected_step(ell,phi,sa,sr,smp,l0,sd,lmax,
                                   mo,mp,5.,draws[i,:,:6],draws[i,:,6:])
            proposal=f.offset(target,angle)
            _,ell,phi=geom.advance(soma,old,soma,target,angle,budget)
            changed[i]=np.linalg.norm(f.offset(ell,phi)-proposal,axis=-1)>1.e-9
    def split(x):
        x=np.asarray(x)
        return x.reshape(len(x),len(keys),8,*x.shape[2:]).swapaxes(0,1)
    return dict(tips=split(tracks),flags=split(flags),changed=split(changed),exposures=split(exposures))


def check():
    rows=[]
    for name,dose in [('slow10',10000),('spare11',3000),('pause11',1000),('rise11',10000),
                      ('sensing11',10000),('desens11',10000)]:
        pairs=[(241,40),(242,40),(241,60)]
        spec=CANDIDATES[name]
        x=batch(spec,pairs,dose)
        errors=[]
        for j,(g,r) in enumerate(pairs):
            with using(spec):
                z=f.simulate(g,'probe',dose,(r,))
            for k in x:
                if k in ('flags','changed'):
                    np.testing.assert_array_equal(x[k][j],z[k][0])
                else:
                    np.testing.assert_allclose(x[k][j],z[k][0],rtol=0,atol=1.e-8)
            errors.append(abs(x['tips'][j]-z['tips'][0]).max())
        rows.append(dict(key=name,dose=dose,n=len(pairs),max_xy_error=max(errors)))
        print(rows[-1],flush=True)
    f.save(OUT/'batch_check.csv',rows)


def run(key,phase,groups):
    path=OUT/phase
    path.mkdir(parents=True,exist_ok=True)
    spec=CANDIDATES[key]
    radii=(40,) if phase=='test' else (40,25,60)
    doses=DOSES if phase=='test' else (100,*DOSES)
    pairs=[(g,r) for g in groups for r in radii]
    start=perf_counter()
    raw={g:dict(name=key,group=g,settings=json.dumps(asdict(spec),sort_keys=True)) for g in groups}
    rows={g:[] for g in groups}
    with compiled() as audit:
        for d in doses:
            data=batch(spec,pairs,d)
            for j,g in enumerate(groups):
                sl=slice(j*len(radii),(j+1)*len(radii))
                rows[g]+=run_one(key,g,d,radii,audit,raw[g],data={k:v[sl] for k,v in data.items()})
    for g in groups:
        np.savez_compressed(path/f'{key}_{g}.npz',**raw[g])
        f.save(path/f'{key}_{g}.csv',rows[g])
    print(phase,key,round(perf_counter()-start,1),flush=True)


def execute(keys,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run,key,phase,TEST) for key,phase in keys]
        for job in as_completed(futures):
            job.result()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--keys',nargs='+')
    a=p.parse_args()
    if a.verify:
        check()
    else:
        plan=json.loads((OUT/'locked.json').read_text('utf8'))
        tasks=[]
        # The distance case includes 40 µm. Test scores will use those same paths.
        for k in plan['test']:
            phase='distance' if k in plan['distance'] else 'test'
            if a.keys and k not in a.keys: continue
            if a.resume and all((OUT/phase/f'{k}_{g}.csv').exists() for g in TEST): continue
            tasks.append((k,phase))
        execute(tasks,a.workers)

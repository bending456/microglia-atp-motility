"""Run fixed-design discovery or blind confirmation with continuous geometry checks."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from dataclasses import asdict
import csv
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np
import clear_focal as f
from clear_audit_kernel import compiled
from physical_stats import group_obs, observe, path_metrics
from mech_design import CANDIDATES, OUT, FIT, TEST, DOSES, motion, signal_change


@contextmanager
def using(spec):
    with patch.object(f,'bounded',partial(motion,spec=spec)), patch.dict(f.PANEL,{'probe':spec.motor}),signal_change(spec):
        yield


def read(file):
    with file.open(encoding='utf8') as s:
        return list(csv.DictReader(s))


def moments(t,year,stop):
    """Equal preparation and responder weighting, equal interval weights within each tip."""
    obs=observe(t,year,stop,10.)
    stride=6 if year==2019 else 4
    a=t[:(241 if year==2019 else 361):stride]
    speed,_,duration,w=path_metrics(t,year,stop)
    n=np.rint(duration*12/stride).astype(int)
    mask=np.arange(len(a)-1)[:,None,None]<n
    v=np.linalg.norm(np.diff(a,axis=0),axis=-1)*(12./stride)
    weight=(w/n)[None,:,:]*mask
    if not w.any():
        raise ValueError('No eligible observations')
    np.testing.assert_allclose([weight.sum(),np.sum(weight*v)],[1.,obs['path']],atol=1e-8)
    g=group_obs(t,year,stop)
    return dict(pred=obs['path'],var=g['var'],radial=obs['radial'],responders=obs['responders'],
                slow=obs['slow'],active=obs['active_speed'],persistence=obs['cosine'],
                hit=obs['hit'],cv=np.sqrt(np.sum(weight*(v-obs['path'])**2))/obs['path'],
                immobile=np.sum(weight*(v<.05)),minutes=g['minutes'])


def run_one(key,g,dose,radii,audit,capture=None,*,data=None):
    spec=CANDIDATES[key]
    if data is None:
        with using(spec):
            data=f.simulate(g,'probe',dose,radii)
    rows=[]
    for j,r in enumerate(radii):
        tips=data['tips'][j]
        signals=data['exposures'][j]
        flags=data['flags'][j]
        body=f.positions(r)-f.focal.CENTER
        a=audit(body,tips)
        if any(v for k,v in a.items() if k.endswith(('_frames','_intervals'))):
            raise ValueError((key,g,dose,r,a))
        v=np.linalg.norm(np.diff(tips,axis=0),axis=-1)*12.
        cap=f.limits(70000+g,spec.motor,8)
        lig=signals[...,1]+f.params('adapted').atp_rel*signals[...,0]
        limits=f.capacity(tips,signals[:,:,0,0],spec.motor,70000+g,lig)
        if (v-cap).max()>1e-7 or v[~flags].max(initial=0)>1e-7 or limits['local_excess']>1e-7:
            raise ValueError('Bounded motion violation')
        dist=np.linalg.norm(tips[:-1],axis=-1)
        before=~np.logical_or.accumulate(dist.min(-1)<=2.,axis=0)
        idx=np.indices(before.shape)
        adp=signals[idx[0],idx[1],1+dist.argmin(-1),1][before]
        if len(adp)==0 or np.any(adp<=0.): raise ValueError('Check ADP exposure')
        con,cells=f.contacts(tips)
        row=dict(key=key,family=spec.family,group=g,dose=dose,radius=r,**con,
                 ever=np.mean([x['ever'] for x in cells]),min_adp=adp.min(),median_adp=np.median(adp),
                 vmax=v.max(),shortest=a['shortest_um'],soma_depth=a['foreign_depth_um'],
                 local_excess=limits['local_excess'],steps=v.size,violations=0,
                 paused=np.mean(~flags),changed=data['changed'][j].mean())
        if r==40:
            for year,stop,tag in [(2019,True,'a'),(2019,False,'m'),(2024,True,'b'),(2024,False,'n')]:
                row.update({tag+'_'+k:x for k,x in moments(tips,year,stop).items()})
        if capture is not None:
            capture[f't{dose}_{r}']=tips
            capture[f'soma{r}']=body
            capture[f'flags{dose}_{r}']=flags
        rows.append(row)
    return rows


def worker(jobs):
    with compiled() as check:
        for phase,key,g,radii,doses in jobs:
            start=perf_counter()
            base=OUT/phase
            dest=base/f'{key}_{g}.csv'
            rows=[]
            raw=dict(name=key,group=g,settings=json.dumps(asdict(CANDIDATES[key]),sort_keys=True))
            for d in doses:
                rows+=run_one(key,g,d,radii,check,raw if phase!='train' else None)
            if phase!='train':
                np.savez_compressed(dest.with_suffix('.npz'),**raw)
            f.save(dest,rows)
            print(phase,key,g,round(perf_counter()-start,2),flush=True)


def execute(phase,keys,groups,workers=3,resume=False):
    folder=OUT/phase
    folder.mkdir(parents=True,exist_ok=True)
    radii={'train':(40,),'test':(40,),'distance':(40,25,60)}[phase]
    doses=DOSES if phase!='distance' else (100,*DOSES)
    jobs=[]
    for name in keys:
        for g in groups:
            path=folder/f'{name}_{g}.csv'
            if resume and path.exists() and len(read(path))==len(radii)*len(doses):
                continue
            jobs.append((phase,name,g,radii,doses))
    if not jobs: return
    if workers==1:
        worker(jobs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(worker,jobs[i::workers]) for i in range(workers)]
            for fut in as_completed(futures): fut.result()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['train','test','distance'])
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--keys',nargs='+')
    p.add_argument('--groups',nargs='+',type=int)
    a=p.parse_args()
    if a.phase=='train':
        default=sorted(CANDIDATES,key=lambda k:({'slow':0,'spare':1,'pause':2,'rise':3,'constant':4}.get(CANDIDATES[k].family,5),k))
        (OUT/'train').mkdir(exist_ok=True,parents=True)
        (OUT/'design.json').write_text(json.dumps({k:asdict(c) for k,c in CANDIDATES.items()},indent=2),'utf8')
    else:
        default=json.loads((OUT/'locked.json').read_text('utf8'))[a.phase]
    execute(a.phase,a.keys or default,a.groups or (FIT if a.phase=='train' else TEST),a.workers,a.resume)

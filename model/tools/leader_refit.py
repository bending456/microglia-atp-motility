"""Paired refits of the 2024 falling speed series with and without priority.

Run from model/ with the same numerical environment and fields as priority60.py.
All candidate selection uses 40 um speed only. Each process is single-threaded.
"""
import argparse, atexit, hashlib, json, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import replace,asdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import pandas as pd
import priority60 as sim
import kinematics_motion as km
from priority60_score import speed,TARGET
from physical_stats import group_obs
from mech_design import FIT,TEST,DOSES

OUT=Path(__file__).resolve().parents[1]/'results'/'leader_refit'
P=(.47,.57,.67,.77,.87)
K=(.28,.38,.48,1.-.24/.57,.78)
ARMS=(('pause','on'),('pause','off'),('slow','on'),('slow','off'),('spare','on'))
MATCH=.02
COLS=['key','family','mode','p','k','stage']

def point(family,mode,p,k,stage):
    assert (family,mode) in ARMS and 0<p<1 and 0<k<1
    return dict(key=f'{family}_{mode}_{round(100*p)}_{round(1e5*k)}',family=family,
                mode=mode,p=p,k=k,stage=stage)

def make(q):
    """Set low activity and fractional inhibition. Keep all other settings fixed."""
    slot=sim.setting(q['family']+'11',q['mode'])
    value=q['p']
    if q['family']=='pause':
        high=.24 if value==.57 and q['k']==K[3] else value*(1.-q['k'])
        strength=0.
    else:
        high=value
        strength=q['k']
    core=replace(slot.motor.motor,low=value,high=high)
    return replace(slot,motor=replace(slot.motor,motor=core),strength=strength)

def batch(points,dose):
    """One eight-cell block per setting per seed. The only changing arrays within
    a training batch are the low/high response values and shortening coefficient.
    Validate all settings via scalar dataclasses and preserve the original RNG.
    """
    training=points[0]['stage']!='test'
    steps=360 if training else 720
    groups=FIT if training else TEST
    radii=(40,)*len(points) if training else (sim.RADII if dose==10000 else (40,60))
    slots=[make(q) for q in points]
    spec=slots[0]
    for s in slots:
        core=replace(s.motor.motor,low=spec.motor.motor.low,high=spec.motor.motor.high)
        assert replace(s,motor=replace(s.motor,motor=core),strength=spec.strength)==spec
    order=list(product(groups,range(len(radii))))
    def vec(values):
        return np.tile(np.repeat(values,8),len(groups))[:,None]
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(sim,'STEPS',steps))
        if training:
            low=vec([s.motor.motor.low for s in slots])
            high=vec([s.motor.motor.high for s in slots])
            response=km.response
            def varying(a,case):
                assert case==spec.motor.motor
                q=a**2/(a**2+case.half**2)
                return low+(high-low)*q,response(a,case)[1]
            ctx.enter_context(patch.object(km,'response',varying))
            spec=replace(spec,strength=vec([s.strength for s in slots]))
        else:
            assert len(points)==1
        ctx.enter_context(patch.object(sim,'setting',lambda name,mode:spec))
        x=sim.simulate(points[0]['key'],points[0]['mode'],dose,radii,groups)
    return x,[(points[j if training else 0],dose,g,radii[j]) for g,j in order]

@lru_cache(None)
def audit():
    ctx=ExitStack()
    check=ctx.enter_context(sim.compiled())
    # Register after tempfile's weakref callback, so the DLL unloads first.
    atexit.register(ctx.close)
    return check

def measure(x,i,q,dose,g,r):
    t=x['tips'][i]
    h=len(t)-1
    a=audit()(sim.f.positions(r)-sim.f.focal.CENTER,t)
    if any(y for k,y in a.items() if k.endswith(('_frames','_intervals'))):
        raise RuntimeError(('geometry',q,dose,g,r,a))
    v=np.linalg.norm(np.diff(t,axis=0),axis=-1)*12
    excess=(v-x['caps'][i]).max()
    miss=v[~x['enabled'][i]].max(initial=0)
    if max(excess,miss)>1.e-7:
        raise ValueError(('capacity',q,dose,g,r,excess,miss))
    nearest=np.linalg.norm(t,axis=-1).min(-1)
    hit=nearest<=2.
    ever=np.logical_or.accumulate(hit,axis=0)
    adp=x['adp'][i][~ever[:-1]]
    assert len(adp) and np.isfinite(adp).all() and adp.min()>0.
    out=dict(**q,dose=dose,radius=r,group=g,min_adp=adp.min(),vmax=v.max(),
             cap_excess=excess,paused_max=miss,shortest=a['shortest_um'],geometry_violations=0)
    for stop,name in [(True,'arrival'),(False,'movie')]:
        y,n=speed(t,2024,stop)
        assert n>0 and np.isfinite(y)
        np.testing.assert_allclose(y,group_obs(t[:361],2024,stop)['mean'],atol=1.e-9,rtol=0.)
        out['v2024_'+name]=y
        out['n2024_'+name]=n
    if h==720:
        joint=hit.all(1)
        time=np.where(hit.any(0),hit.argmax(0)/12.,60.)
        out.update(first_joint=joint.argmax()/12. if joint.any() else 60.,
                   early=np.linalg.norm(np.diff(t[:121:4],axis=0),axis=-1).sum(0).mean()/10.,
                   advance=(nearest[0]-nearest[120]).mean(),
                   late60=hit[-120:].sum(1).mean(),lost=(ever & ~hit).any(0).sum())
        for mn in [30,60]:
            j=mn*12
            out.update({f'hit{mn}':ever[j].sum(),f'joint{mn}':int(joint[:j+1].any()),
                        f'rmst{mn}':np.minimum(time,mn).mean()})
    return out

def job(args):
    points,dose=args
    tic=perf_counter()
    x,order=batch(points,dose)
    rows=[measure(x,i,*meta) for i,meta in enumerate(order)]
    code=points[0]
    if code['stage']=='test':
        folder=OUT/'tracks'
        folder.mkdir(exist_ok=True,parents=True)
        radii=sorted(set(r[3] for r in order))
        path=folder/(code['key']+'_'+str(dose)+'.npz')
        np.savez_compressed(path,tips=x['tips'],enabled=x['enabled'],adp=x['adp'],ranks=x['ranks'],
            groups=TEST,radii=radii,dose=dose,key=code['key'],spec=json.dumps(asdict(make(code))))
    print(code['stage'],code['key'],dose,len(rows),round(perf_counter()-tic,2),'seconds',flush=True)
    return rows

def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.16g')

def send(pool,points,size=9):
    tasks=[]
    for family,mode in ARMS:
        sub=[q for q in points if q['family']==family and q['mode']==mode]
        for i in range(0,len(sub),size):
            for d in DOSES:tasks.append(pool.submit(job,(sub[i:i+size],d)))
    df=pd.DataFrame([r for s in as_completed(tasks) for r in s.result()])
    assert not df.duplicated(['key','dose','radius','group']).any()
    return df.sort_values(['key','dose','radius','group']).reset_index(drop=True)

def scores(df,training):
    rows=[]
    for keys,block in df.groupby(COLS+['radius']):
        if not training and keys[-1] not in (40,60):continue
        groups=FIT if training else TEST
        assert sorted(block.group.unique())==list(groups)
        assert len(block)==len(groups)*len(DOSES)
        record=dict(zip(COLS+['radius'],keys))
        for obs,pre in [('arrival',''),('movie','movie_')]:
            m=block.groupby('dose')['v2024_'+obs].mean().reindex(DOSES)
            assert np.isfinite(m.values).all()
            record.update({pre+'v'+str(d//1000):m[d] for d in DOSES})
            record[pre+'mae']=np.abs(m.values-[TARGET[2024][d] for d in DOSES]).mean()
        rows.append(record)
    return pd.DataFrame(rows)

def winners(screen):
    rank=screen.sort_values(['mae','key']).drop_duplicates(['family','mode'])
    assert len(rank)==len(ARMS)
    return [point(q.family,q.mode,q.p,q.k,'test') for q in rank.itertuples()]

def train(pool):
    grid=[point(family,mode,p,k,'grid') for (family,mode),p,k in product(ARMS,P,K)]
    main=send(pool,grid)
    assert len(main)==len(grid)*12 and set(main.radius)=={40}
    save(main,'grid')
    local=[]
    for q in winners(scores(main,True)):
        for dx,dy in product((-.05,0.,.05),repeat=2):
            if dx or dy:local.append(point(q['family'],q['mode'],round(q['p']+dx,2),q['k']+dy,'local'))
    assert len(set(q['key'] for q in grid+local))==len(grid+local)
    allrows=pd.concat([main,send(pool,local)],ignore_index=True)
    assert len(allrows)==len(ARMS)*33*12
    save(allrows,'training')
    tab=scores(allrows,True)
    selected=winners(tab)
    tab['selected']=tab.key.isin([q['key'] for q in selected]).astype(int)
    save(tab,'screen')
    lock=dict(selected=selected,groups=FIT,holdout=TEST,doses=DOSES,targets=TARGET[2024],
              radius=40,test_match_tolerance=MATCH,
              training_hash=hashlib.sha256((OUT/'training.csv').read_bytes()).hexdigest())
    path=OUT/'locked.json'
    txt=json.dumps(lock,indent=2)
    if path.exists() and path.read_text('utf8')!=txt:
        raise ValueError('Locked training records changed. Use fresh extraction.')
    path.write_text(txt,'utf8')
    print(tab.query('selected==1').to_string(index=False),flush=True)

def test(pool):
    lock=json.loads((OUT/'locked.json').read_text('utf8'))
    assert hashlib.sha256((OUT/'training.csv').read_bytes()).hexdigest()==lock['training_hash']
    df=send(pool,lock['selected'],1)
    assert len(df)==len(ARMS)*len(TEST)*9
    save(df,'preparations')
    tab=scores(df,False)
    save(tab,'speed')
    fields=COLS+['dose','radius']
    agg={k:('sum' if k.startswith(('hit','joint','lost','geometry')) else
        'min' if k in ('min_adp','shortest') else
        'max' if k in ('vmax','cap_excess','paused_max') else 'mean')
        for k in df if k not in fields+['group']}
    summary=df.groupby(fields,as_index=False).agg(agg)
    save(summary,'summary')
    print(tab.to_string(index=False),flush=True)
    print(summary.query('radius==60 and dose==10000').to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['both','train','test'],default='both')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if args.stage!='test':
        with ProcessPoolExecutor(max_workers=args.workers) as pool:train(pool)
    if args.stage!='train':
        with ProcessPoolExecutor(max_workers=args.workers) as pool:test(pool)


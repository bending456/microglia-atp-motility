"""Exploratory neighborhood and new-seed check. Run after leader_refit_check.py."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from unittest.mock import patch
import leader_refit as fit
from leader_refit_check import load, save, check_lock, calc
import numpy as np
import pandas as pd

FRESH=tuple(range(253,261))

def job(item):
    q,groups=item
    spec=fit.make(q)
    with patch.object(fit.sim,'setting',lambda name,mode:spec):
        x=fit.sim.simulate(q['key'],q['mode'],10000,(60,),groups)
    records=[fit.measure(x,i,q,10000,g,60) for i,g in enumerate(groups)]
    folder=fit.OUT/'diagnostic_tracks'
    folder.mkdir(exist_ok=True,parents=True)
    path=folder/(q['key']+'_'+str(groups[0])+'.npz')
    np.savez_compressed(path,tips=x['tips'],enabled=x['enabled'],adp=x['adp'],ranks=x['ranks'],
                        groups=groups,radii=[60],dose=10000,key=q['key'],spec=json.dumps(asdict(spec)))
    with np.load(path) as saved:
        for tr,row in zip(saved['tips'],records,strict=True):
            a=np.linalg.norm(tr,axis=-1).min(-1)<=2
            values=[]
            for cell in a.T:
                values.append(np.flatnonzero(cell)[0]/12 if cell.any() else 60.)
            assert row['hit60']==a.any(0).sum() and row['joint60']==int(a.all(1).any())
            assert abs(row['rmst60']-np.mean(values))<1.e-10
            for stop,rule in [(True,'arrival'),(False,'movie')]:
                assert abs(row['v2024_'+rule]-calc(tr,stop)[0])<1.e-10
    print(q['key'],groups[0],len(records),'verified',flush=True)
    return records

def signed():
    rows=[]
    for q in load('speed').to_dict('records'):
        for dose,target in fit.TARGET[2024].items():
            t='v'+str(dose//1000)
            rows.append(dict(key=q['key'],family=q['family'],mode=q['mode'],dose=dose,
                             radius=q['radius'],target=target,prediction=q[t],residual=q[t]-target,
                             movie=q['movie_'+t],movie_residual=q['movie_'+t]-target))
    save(rows,'signed')

def summary(records,screen,name):
    a=records.merge(screen[['key','selected','mae']],on='key',validate='many_to_one').rename(
        columns={'mae':'training_mae'}).sort_values(['key','group'])
    assert not a.duplicated(['key','group']).any()
    assert (a.groupby('key').size()==8).all()
    save(a,name+'_preparations')
    columns=['key','family','mode','p','k','dose','radius','training_mae','selected']
    ag={k:'sum' if k.startswith(('hit','joint','lost','geometry')) else
            'min' if k in ('min_adp','shortest') else
            'max' if k in ('vmax','cap_excess','paused_max') else 'mean'
            for k in a if k not in columns+['group','stage']}
    b=a.groupby(columns,as_index=False).agg(ag)
    save(b,name)
    print(b[['key','selected','training_mae','v2024_arrival','rmst60','hit60','joint60']].to_string(index=False))
    return a,b

def execute(workers):
    lock=check_lock()
    signed()
    screen=load('screen')
    best=screen.groupby(['family','mode']).mae.transform('min')
    near=screen[(screen.mae-best)<=.02]
    alternatives=[fit.point(q.family,q.mode,q.p,q.k,'test') for q in near.query('selected==0').itertuples()]
    primary=load('preparations').query('dose==10000 and radius==60')
    assert len(near)==8 and len(alternatives)==3
    items=[(q,fit.TEST) for q in alternatives]+[(q,FRESH) for q in lock['selected']]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows=pd.DataFrame([r for s in pool.map(job,items) for r in s])
    assert len(rows)==64 and rows.geometry_violations.sum()==0
    _,a=summary(pd.concat([primary,rows[rows.group.isin(fit.TEST)]]),screen,'alternatives')
    b,_=summary(rows[rows.group.isin(FRESH)],screen,'fresh')
    assert set(a.key)==set(near.key)
    ranges=a.groupby(['family','mode']).agg(settings=('key','count'),
        rmst_min=('rmst60','min'),rmst_max=('rmst60','max'),hit_min=('hit60','min'),
        hit_max=('hit60','max'),joint_min=('joint60','min'),joint_max=('joint60','max')).reset_index()
    save(ranges,'ranges')
    paired=[]
    for family in ['pause','slow','spare']:
        off='pause' if family=='pause' else 'slow'
        u=b[(b.family==family)&(b['mode']=='on')].set_index('group').sort_index()
        v=b[(b.family==off)&(b['mode']=='off')].set_index('group').sort_index()
        assert tuple(u.index)==tuple(v.index)==FRESH
        diff=v.rmst60-u.rmst60
        paired.append(dict(family=family,delay=diff.mean(),minimum=diff.min(),maximum=diff.max(),
                    positive=(diff>0).sum(),joint_on=u.joint60.sum(),joint_off=v.joint60.sum(),
                    hit_on=u.hit60.sum(),hit_off=v.hit60.sum()))
    save(paired,'fresh_paired')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    execute(p.parse_args().workers)


"""Verify all one-hour records from saved coordinates and report paired effects.

Call after leader_refit.py. Optional --prior matches grid repeats to the old
2024 training screen when it is available in a research checkout.
"""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[1]/'results/leader_refit'
TARGET=np.array([1.54,1.22,.97])
DOSES=[1000,3000,10000]
SEEDS=list(range(245,253))
def load(n):
    return pd.read_csv(BASE/(n+'.csv'),float_precision='round_trip')

def save(rows,n):
    d=pd.DataFrame(rows)
    d.to_csv(BASE/(n+'.csv'),index=False,float_format='%.16g')
    return d

def calc(t,stop):
    """Independent observer using one loop per cell and an explicit tip mask."""
    y=t[:361:4]
    means=[]
    for j in range(8):
        norms=np.linalg.norm(y[:,j],axis=-1)
        d=np.linalg.norm(np.diff(y[:,j],axis=0),axis=-1)
        obs=[]
        for i in range(6):
            hits=np.flatnonzero(norms[:,i]<=2)
            end=hits[0] if stop and hits.size else len(y)-1
            if norms[0,i]>2 and norms[end,i]<norms[0,i]:
                obs.append(3*d[:end,i].mean())
        if len(obs)>=3:means.append(np.mean(obs))
    return np.mean(means),len(means)

def check_lock():
    lock=json.loads((BASE/'locked.json').read_text('utf8'))
    assert lock['groups']==[241,242,243,244] and lock['holdout']==SEEDS
    assert lock['test_match_tolerance']==.02
    assert hashlib.sha256((BASE/'training.csv').read_bytes()).hexdigest()==lock['training_hash']
    train=load('training')
    tab=load('screen')
    assert len(train)==1980 and len(tab)==165
    assert set(train.group)==set(lock['groups']) and set(train.radius)=={40}
    assert set(train.dose)==set(DOSES)
    assert not train.duplicated(['key','group','dose']).any()
    assert not (train.geometry_violations.astype(bool)).any()
    assert train.min_adp.min()>0 and max(train.paused_max.max(),train.cap_excess.max())<1.e-7
    train_speed=train.groupby(['key','dose']).v2024_arrival.mean().unstack()
    assert list(train_speed.columns)==DOSES
    mae=(train_speed-TARGET).abs().mean(axis=1)
    np.testing.assert_allclose(tab.mae,mae.loc[tab.key],rtol=0,atol=1.e-12)
    assert set(tab.query('selected==1').key)=={q['key'] for q in lock['selected']}
    for _,block in tab.groupby(['family','mode']):
        assert len(block)==33 and block.selected.sum()==1
        q=block.sort_values(['mae','key']).iloc[0]
        assert q.selected==1
        grid=block.query('stage=="grid"')
        assert len(grid)==25
        g=grid.sort_values(['mae','key']).iloc[0]
        loc=block.query('stage=="local"')
        pairs=set(zip(np.rint((loc.p-g.p)*20).astype(int),np.rint((loc.k-g.k)*20).astype(int)))
        assert pairs=={(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j}
    return lock

def check_prior():
    old=pd.read_csv(BASE.parent/'mechanism/screen.csv').query('study==2024').set_index('key')
    grid=load('screen').query('mode=="on" and stage=="grid"')
    rows=[]
    for fam in ('pause','slow','spare'):
        for i,p in enumerate((.47,.57,.67)):
            for j,k in enumerate((.38,1.-.24/.57,.78)):
                a=old.loc[fam+str(i)+str(j)]
                b=grid[(grid.family==fam)&(grid.p.sub(p).abs()<1.e-12)&(grid.k.sub(k).abs()<1.e-12)]
                assert len(b)==1
                d={x:abs(a[x]-b.iloc[0][x]) for x in ['v1','v3','v10','mae','movie_mae']}
                rows.append(dict(old=a.name,new=b.iloc[0].key,max_abs=max(d.values()),**d))
    dx=save(rows,'original_27')
    print('27 original settings, max speed or MAE difference',dx.max_abs.max())
    assert dx.max_abs.max()<1.e-8

def check_tracks(lock):
    z=load('preparations')
    assert set(z.key)=={q['key'] for q in lock['selected']}
    assert len(z)==360 and not z.duplicated(['key','group','dose','radius']).any()
    z=z.set_index(['key','dose','group','radius']).sort_index()
    errors=[]
    cells=[]
    for entry in lock['selected']:
        key=entry['key']
        for dose in DOSES:
            with np.load(BASE/'tracks'/f'{key}_{dose}.npz') as raw:
                assert raw['key']==key and raw['dose']==dose
                rx=[25,40,50,55,60] if dose==10000 else [40,60]
                assert list(raw['groups'])==SEEDS and list(raw['radii'])==rx
                x=raw['tips']
                allowed=raw['enabled']
                adp=raw['adp']
            assert x.shape==(len(rx)*8,721,8,6,2)
            assert np.isfinite(x).all()
            for i,t in enumerate(x):
                g=SEEDS[i//len(rx)]
                r=rx[i%len(rx)]
                row=z.loc[key,dose,g,r]
                assert row['mode']==entry['mode'] and row['family']==entry['family']
                assert abs(row.p-entry['p'])<1.e-12 and abs(row.k-entry['k'])<1.e-12
                dist=np.linalg.norm(t,axis=-1).min(-1)
                first=np.array([np.flatnonzero(c<=2)[0] if min(c)<=2 else 721 for c in dist.T])
                n=(dist<=2).sum(axis=1)
                joint=np.flatnonzero(n==8)
                jt=joint[0] if joint.size else 721
                steps=np.linalg.norm(np.diff(t,axis=0),axis=-1)*12
                assert steps[~allowed[i]].max(initial=0)<1.e-7
                assert adp[i][np.arange(720)[:,None]<first].min()>0 and steps.max()<10.+1.e-7
                values=dict(first_joint=min(jt,720)/12.,vmax=steps.max(),
                            early=np.linalg.norm(np.diff(t[:121:4],axis=0),axis=-1).mean()*3,
                            advance=dist[0].mean()-dist[120].mean(),late60=n[-120:].mean())
                for h in [30,60]:
                    values[f'hit{h}']=(first<=h*12).sum()
                    values[f'joint{h}']=int(jt<=h*12)
                    values[f'rmst{h}']=np.clip(first,0,h*12).mean()/12
                for stop,rule in [(True,'arrival'),(False,'movie')]:
                    values['v2024_'+rule],values['n2024_'+rule]=calc(t,stop)
                errors.append(max(abs(row[k]-v) for k,v in values.items()))
                for cell,index in enumerate(first,1):
                    cells.append(dict(key=key,mode=row['mode'],family=row.family,dose=dose,radius=r,group=g,
                                      cell=cell,minutes=min(index,720)/12,event=int(index<=720)))
    save(cells,'cells')
    assert max(errors)<1.e-8
    print(len(errors),'trajectories, max endpoint difference',max(errors))
    return z.reset_index()

def compare(preps,lock):
    speed=load('speed').set_index(['family','mode','radius'])
    summary=load('summary').set_index(['family','mode','dose','radius'])
    assert len(speed)==10 and len(summary)==45
    for key,row in speed.iterrows():
        fam,mode,r=key
        b=preps[(preps.family==fam)&(preps['mode']==mode)&(preps.radius==r)]
        for rule,k in [('arrival',''),('movie','movie_')]:
            v=b.groupby('dose')['v2024_'+rule].mean()
            np.testing.assert_allclose(v,row[[k+'v1',k+'v3',k+'v10']].to_numpy(dtype=float))
            assert abs(np.abs(v.values-TARGET).mean()-row[k+'mae'])<1.e-12
    a=[]
    for (d,r),b in preps.groupby(['dose','radius']):
        for family in ('pause','slow','spare'):
            off='pause' if family=='pause' else 'slow'
            sides=[]
            for fam,mode in [(family,'on'),(off,'off')]:
                h=b[(b.family==fam)&(b['mode']==mode)].set_index('group').sort_index()
                assert list(h.index)==SEEDS
                m=summary.loc[fam,mode,d,r]
                assert m.joint60==h.joint60.sum() and m.hit60==h.hit60.sum()
                assert abs(m.rmst60-h.rmst60.mean())<1.e-10
                sides.append(h)
            u,v=sides
            delta=v.rmst60-u.rmst60
            on_mae=speed.loc[family,'on',40].mae
            off_mae=speed.loc[off,'off',40].mae
            gap=abs(on_mae-off_mae)
            a.append(dict(family=family,dose=d,radius=r,mae_on=on_mae,mae_off=off_mae,gap=gap,
                          matched40=int(gap<=lock['test_match_tolerance']),
                          rmst_on=u.rmst60.mean(),rmst_off=v.rmst60.mean(),delay=delta.mean(),
                          minimum=delta.min(),maximum=delta.max(),positive=(delta>0).sum(),
                          joint_on=u.joint60.sum(),joint_off=v.joint60.sum(),hit_on=u.hit60.sum(),hit_off=v.hit60.sum(),
                          rmst_joint_on=u.first_joint.mean(),rmst_joint_off=v.first_joint.mean()))
    table=save(a,'comparisons')
    print(table.query('radius==60 and dose==10000').to_string(index=False))

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--prior',action='store_true')
    args=p.parse_args()
    lock=check_lock()
    if args.prior:check_prior()
    compare(check_tracks(lock),lock)


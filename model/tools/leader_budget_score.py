"""Recompute budget-control outcomes from the native coordinates, without model imports."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]/'results/leader_budget'
MOTORS = ['pause11','spare11','slow10']
ARMS = ['signal','nearest','random','off']
KEY = ['key','mode','dose','radius']
EPS = 1.e-10


def rows(name):
    with np.load(BASE/(name+'.npz')) as z:
        assert str(z['key'])==name and list(z['arms'])==ARMS
        groups,radii = z['groups'],z['radii']
        assert list(groups)==list(range(245,253)) and list(radii)==[25,40,50,55,60]
        assert int(z['dose'])==10000
        cases = json.loads(str(z['verification']))
        xy,cap,ranks,signals,enabled,common,req,safe = (z[k] for k in (
            'tips','vmax','ranks','local','enabled','common','proposed','cleared'))
    assert np.isfinite(xy).all() and (xy[:,:,0]==xy[:1,:,0]).all()
    assert (np.minimum.reduce(safe,axis=0) >= 0).all()
    assert (safe <= req.min(0) + 1.e-8).all()
    assert np.array_equal(common,np.where(safe.min(0)<EPS,0.,safe.min(0)))
    assert ((req.min(0)>=EPS)|(common==0)).all()
    assert np.array_equal(enabled,enabled[3:4]|(ranks[...,None]==np.arange(6)))
    assert (ranks[0]==signals[0]).all() and (ranks[3]==-1).all()
    assert (ranks[1:3]==ranks[1:3,:,:1]).all()
    index = {(r['mode'],r['group'],r['radius']):r for r in cases}
    prepared,individual = [],[]
    for j,(g,r) in enumerate((g,r) for g in groups for r in radii):
        length = np.linalg.norm(np.diff(xy[:,j],axis=1),axis=-1)
        budgets = length.sum(-1)
        err = np.ptp(budgets,axis=0).max()
        errsum = np.ptp(budgets.sum(1),axis=0).max()
        assert err<1.e-8 and errsum<1.e-7
        assert abs(budgets-common[j]).max() < 1.e-8
        near = np.linalg.norm(xy[0,j,0],axis=-1).argmin(-1)
        assert np.array_equal(near,ranks[1,j,0])
        rand = np.random.default_rng([972347,g]).integers(6,size=8)
        assert np.array_equal(rand,ranks[2,j,0])
        for a,arm in enumerate(ARMS):
            ident = dict(key=name,mode=arm,dose=10000,group=g,radius=r)
            audit = index[arm,g,r]
            assert not any(x for k,x in audit.items() if k.endswith(('_frames','_intervals')))
            assert audit['min_adp']>0.
            x = xy[a,j]
            dist = np.linalg.norm(x,axis=-1)
            nearest = dist.min(-1)
            hit = nearest<=2.
            history = np.logical_or.accumulate(hit,axis=0)
            joint = hit.all(1)
            arrival = np.where(hit.any(0),hit.argmax(0)/12,np.inf)
            first_joint = joint.argmax()/12 if joint.any() else np.inf
            pre = ~history[:-1]
            applied = ranks[a,j]
            local = signals[a,j]
            delta = length[a]
            excess = np.max(12*delta-cap[j])
            disabled = np.max(12*delta[~enabled[a,j]],initial=0.)
            assert excess<=1.e-7 and disabled<=1.e-7
            changed = ((local!=local[:1])&pre).any(0)
            early = np.linalg.norm(np.diff(x[:121:4],axis=0),axis=-1)
            res = dict(ident,early=early.sum(0).mean()/10,advance=(nearest[0]-nearest[120]).mean(),
                native10=delta[:120].sum(0).mean()/10,native60=delta.sum(0).mean()/60,
                jrmst60=min(60.,first_joint),lost=(history&~hit).any(0).sum(),
                active10=enabled[a,j,:120].mean(),first=arrival.min() if hit.any() else np.nan,
                zero10=(common[j,:120]==0).mean(),zero60=(common[j]==0).mean(),
                requested60=req[a,j].sum(0).mean()/360,
                percent_retained=100*common[j].sum()/req[a,j].sum(),
                path_error=err,cumulative_error=errsum,
                cap_excess=excess,disabled_vmax=disabled,vmax=12*delta.max(),
                min_adp=audit['min_adp'],min_length=audit['shortest_um'],geometry_violations=0,
                label_near0=(applied[0]==near).sum(),signal_near0=(local[0]==near).sum(),
                pre_steps=pre.sum(),pre_signal_fixed=((local==near)&pre).sum(),
                pre_signal_near=((local==dist[:-1].argmin(-1))&pre).sum(),
                pre_signal_changed=changed.sum(),zero_steps=(common[j]==0).sum())
            for mn in [30,60]:
                end=mn*12
                res.update({f'hit{mn}':history[end].sum(),
                            f'joint{mn}':int(joint[:end+1].any()),
                            f'rmst{mn}':np.minimum(arrival,mn).mean(),
                            f'late{mn}':hit[end-119:end+1].sum(1).mean()})
            prepared.append(res)
            for i,tm in enumerate(arrival):
                individual.append(dict(ident,cell=i+1,initial_nearest=near[i],label=applied[0,i],
                    random_index=rand[i],signal_changed=int(changed[i]),event=int(np.isfinite(tm)),
                    minutes=min(tm,60.),path_um=budgets[a,:,i].sum(),zero_steps=(common[j,:,i]==0).sum(),
                    advance=nearest[0,i]-nearest[120,i],lost=int((history[:,i]&~hit[:,i]).any())))
    return prepared,individual


def save(frame,file):
    frame.to_csv(BASE/(file+'.csv'),index=False,float_format='%.12g')


def score(keys):
    rows_all = [rows(key) for key in keys]
    prep,cells = [pd.concat([pd.DataFrame(r) for r in s],ignore_index=True)
                  for s in zip(*rows_all)]
    assert len(prep)==160*len(keys) and not prep.duplicated(KEY+['group']).any()
    assert len(cells)==8*len(prep)
    summary_rules = {}
    for k in prep:
        if k in KEY+['group']: continue
        if k.startswith(('hit','joint','pre_','label_','signal_')) or k in ['lost','zero_steps','geometry_violations']:
            f='sum'
        elif k in ['path_error','cumulative_error','cap_excess','disabled_vmax','vmax']:
            f='max'
        elif k in ['min_length','min_adp','first']:
            f='min'
        else:
            f='mean'
        summary_rules[k]=f
    summary=prep.groupby(KEY,as_index=False).agg(summary_rules)
    summary['signal_fixed_fraction']=summary.pre_signal_fixed/summary.pre_steps
    summary['signal_nearest_fraction']=summary.pre_signal_near/summary.pre_steps
    pairs=[]
    metrics = ['early','advance','native10','native60','hit30','hit60','joint30','joint60',
               'rmst30','rmst60','jrmst60','late60']
    for (key,r),s in prep.groupby(['key','radius']):
        arms = {a:t.set_index('group').sort_index() for a,t in s.groupby('mode')}
        for a in ARMS[1:]:
            diff = arms[a][metrics]-arms['signal'][metrics]
            assert np.isfinite(diff).all().all() and len(diff)==8
            for k,v in diff.items():
                pairs.append(dict(key=key,radius=r,contrast=a+' minus signal',metric=k,
                           mean=v.mean(),sd=v.std(),minimum=v.min(),maximum=v.max(),
                           n_positive=(v>1.e-8).sum(),n_negative=(v< -1.e-8).sum()))
    if set(keys)==set(MOTORS):
        for tab,file in [(prep,'preparations'),(cells,'cells'),(summary,'summary'),
                         (pd.DataFrame(pairs),'paired')]:
            save(tab,file)
    print(summary[summary.radius==60][['key','mode','native10','advance','hit30','joint30',
       'hit60','joint60','rmst60','jrmst60','label_near0','pre_signal_changed',
       'signal_fixed_fraction','zero60','vmax']].round(4).to_string(index=False))
    print('runs',len(prep),'cell steps per arm',len(prep)*8*720//4,'worst step and cumulative error',
          summary.path_error.max(),summary.cumulative_error.max(),'max speed',summary.vmax.max())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keys',nargs='+',choices=MOTORS,default=MOTORS)
    score(parser.parse_args().keys)


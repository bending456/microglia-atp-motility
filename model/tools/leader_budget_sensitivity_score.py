"""Rescore uncoupled-after-first-contact pairs and audit the four-arm budgets."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from priority60_score import speed

BASE = Path(__file__).resolve().parents[1]/'results/leader_budget'
MOTORS = ['pause11','spare11','slow10']
ARMS = ['signal','nearest','random','off']


def save(df,label):
    df.to_csv(BASE/f'sensitivity{label}.csv',index=False,float_format='%.12g')


def pairs():
    rows=[]
    for key in MOTORS:
        for mode in ARMS[1:]:
            with np.load(BASE/f'sensitivity_{key}_{mode}.npz') as z:
                t,h,cap,e = z['tips'],z['paired'],z['caps'],z['enabled']
                assert str(z['key'])==key and str(z['mode'])==mode
                assert int(z['radius'])==60 and int(z['dose'])==10000 and float(z['jitter'])==1.
                assert np.array_equal(z['groups'],np.arange(245,253))
                for a in json.loads(str(z['verification'])):
                    assert not any(x for k,x in a.items() if k.endswith(('_frames','_intervals')))
            d = np.linalg.norm(np.diff(t,axis=2),axis=-1)
            assert (12*d-cap[None,:,None]).max()<1.e-7 and (12*d[~e]).max(initial=0.)<1.e-7
            nearest = np.linalg.norm(t,axis=-1).min(-1)
            assert np.array_equal(t[0,:,0],t[1,:,0])
            hits = nearest<=2.
            end = np.where(hits.any(2),hits.argmax(2),721)
            kept = np.minimum(end.min(0),720)
            assert np.array_equal(h, np.arange(720)[None,:,None]<kept[:,None])
            err = np.ptp(d.sum(-1),axis=0)*h
            path = (d.sum(-1)*h).sum(2)
            assert path.min()>0. and err.max()<1.e-8
            assert np.ptp(path,axis=0).max()<1.e-7
            closure = nearest[:,:,0]-np.take_along_axis(nearest,kept[None,:,None],axis=2)[:,:,0]
            efficiency = closure/path
            for i,g in enumerate(range(245,253)):
                for j in range(8):
                    a,b = end[:,i,j]
                    rows.append(dict(key=key,mode=mode,group=g,cell=j+1,
                        signal_rmst=min(720,a)/12,control_rmst=min(720,b)/12,
                        delta_rmst=(min(720,b)-min(720,a))/12,
                        signal_hit=int(a<=720),control_hit=int(b<=720),
                        signal_wins=int(a<b),control_wins=int(a>b),tied_hit=int(a==b and a<=720),
                        neither=int(a==721 and b==721),signal_eff=efficiency[0,i,j],
                        control_eff=efficiency[1,i,j],delta_eff=efficiency[0,i,j]-efficiency[1,i,j],
                        signal_closure=closure[0,i,j],control_closure=closure[1,i,j],
                        shared_path=path[0,i,j],shared_minutes=kept[i,j]/12,
                        step_error=err[i,:,j].max(),cumulative_error=abs(path[0,i,j]-path[1,i,j]),
                        vmax=12*d[:,i,:,j].max()))
    df=pd.DataFrame(rows)
    fields=['key','mode']
    counts=['signal_hit','control_hit','signal_wins','control_wins','tied_hit','neither']
    rules={k:'sum' if k in counts else ('max' if k in ['vmax','cumulative_error','step_error'] else 'mean')
           for k in df if k not in fields+['group','cell']}
    prep=df.groupby(fields+['group'],as_index=False).agg(rules)
    summary=prep.groupby(fields,as_index=False).agg(rules)
    for k in ['delta_rmst','delta_eff']:
        extra=prep.groupby(fields)[k].agg(['min','max',lambda x:(x>1.e-8).sum(),lambda x:(x< -1.e-8).sum()])
        extra.columns=[k+s for s in ['_min','_max','_positive','_negative']]
        summary=summary.merge(extra.reset_index(),on=fields,validate='1:1')
    assert len(df)==576 and len(prep)==72 and len(summary)==9
    assert (summary[counts[2:]].sum(1)==64).all()
    save(df,'_cells')
    save(prep,'_preparations')
    save(summary,'')
    print(summary.round(4).to_string(index=False))


def original():
    rows=[]
    for key in MOTORS:
        with np.load(BASE/f'{key}.npz') as z:
            assert list(z['arms'])==ARMS
            radii=list(z['radii'])
            tips,prop,safe,common = (z[k] for k in ['tips','proposed','cleared','common'])
        # Weight simultaneous minima equally. The minimum on the second pass
        # matters only when clearance actually cuts the first-pass ceiling.
        before_min = prop.min(0)
        binding = prop<=before_min+1.e-10
        binder = binding/binding.sum(0)
        post = safe<=safe.min(0)+1.e-10
        cutter = post/post.sum(0)
        reduced = common<before_min-1.e-10
        for r in [40,60]:
            ix = slice(radii.index(r),None,len(radii))
            t = tips[:,ix]
            hit = np.linalg.norm(t[:,:,:-1],axis=-1).min(-1)<=2
            prior = np.logical_or.accumulate(hit,axis=2)
            paired = ~prior.any(0)
            for a,arm in enumerate(ARMS):
                v = [speed(x,2024,True) for x in t[a]]
                w = [speed(x,2024,False) for x in t[a]]
                k = dict(key=key,mode=arm,radius=r,dose=10000,
                         v2024_arrival=np.nanmean([i for i,j in v]),v2024_movie=np.nanmean([i for i,j in w]),
                         valid_arrival=sum(j>0 for i,j in v),valid_movie=sum(j>0 for i,j in w),
                         eligible_arrival=sum(j for i,j in v),eligible_movie=sum(j for i,j in w))
                for label,mask in [('all',np.ones_like(paired)),('before',paired),('after',~paired)]:
                    assert mask.any()
                    remain = common[ix][mask].sum()/prop[a,ix][mask].sum()
                    k.update({label+'_steps':mask.sum(),label+'_retained':remain,
                        label+'_binding':binder[a,ix][mask].mean(),
                        label+'_binding_arrived':(binder[a,ix][mask]*prior[a][mask]).mean(),
                        label+'_zero':(common[ix][mask]==0).mean(),
                        label+'_clear_reduced':reduced[ix][mask].mean(),
                        label+'_cutter':cutter[a,ix][reduced[ix]&mask].mean() if (reduced[ix]&mask).any() else np.nan})
                rows.append(k)
    d=pd.DataFrame(rows)
    for label in ['all','before','after']:
        assert np.allclose(d.groupby(['key','radius'])[label+'_binding'].sum(),1.)
    save(d,'_original')
    print(d.loc[d.radius==60].round(3).to_string(index=False))


if __name__=='__main__':
    pairs()
    original()


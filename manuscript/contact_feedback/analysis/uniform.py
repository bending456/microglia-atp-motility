"""Matched control holding total proposed primary extension fixed at each state.

Run after producing the matched 60 um archives and radius_cells.csv.
--tables-only uses uniform_cells.csv and does not require trajectory archives.
All runs keep the local contact withdrawal rule. The control removes the
arm-specific distribution of the added brake on positive growth.
"""
import sys,csv
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'model'/'tools'))
import contact as c
from ramified_geometry import endpoints
from membrane_compare_analysis import interval

def read(name):
    with (HERE/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def save(name,r):
    with (HERE/('uniform_'+name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]))
        w.writeheader()
        w.writerows(r)

def measure(z,case,groups,radius):
    xy=z['tips']
    off=xy-z['soma'][:,None]
    d=z['length']
    _,end=endpoints(off,d,z['angle'])
    touch=(np.linalg.norm(xy,axis=-1)<=2.)|((d>0)&(np.linalg.norm(end+z['soma'][:,None],axis=-1)<=2.))
    assert np.array_equal(touch[:-1],z['touched'])
    gain=np.linalg.norm(off,axis=-1)
    gain-=gain[0:1].copy()
    good=(gain>=5.-1.e-8)&(gain-np.sort(gain,axis=2)[:,:,-2:-1]>=2.-1.e-8)
    for i in range(len(groups)*8):
        hit=touch[:,i].any(1)
        yield dict(radius=radius,case=case,group=groups[i//8],cell=i%8+1,
            **{'held'+str(t):int(good[96:t*12+1,i].all(0).any()) for t in (10,30,60)},
            hit60=int(hit.any()),at60=int(hit[-1]),rmst60=float(hit.argmax()/12. if hit.any() else 60.),
            lost=int((np.maximum.accumulate(hit)&~hit).any()),multi=int((touch[:,i].sum(1)>1).any()),
            dwell=float(hit[:-1].sum()/12.))

def experiment(stage):
    groups=c.FRESH if stage=='freshpairs' else c.FIRST
    radius=40 if stage=='radius' else 60
    if radius==60:
        with np.load(c.path((stage,'contact',10000,60,groups))) as ref:
            sel=list(measure(ref,'selective',groups,60))
            previous=ref['tips']
    else:
        sel=[dict(radius=40,**{k:v for k,v in r.items() if k!='daughter'}) for r in read('radius_cells') if r['case']=='contact']
        for r in sel: r['case']='selective'
    base=c.response
    move=c.old.regulate
    raw=None
    logs=[]
    def record(spec,prev,touch,ext,ret):
        nonlocal raw
        assert raw is None
        raw=ext
        return base(spec,prev,touch,ext,ret)
    def equal(ell,phi,goal,angle,ext,ret):
        nonlocal raw
        pos=np.maximum(goal-ell,0.)
        targeted=pos*ext
        initial=pos*raw
        before=initial.sum(1,keepdims=True)
        after=targeted.sum(1,keepdims=True)
        scale=np.divide(after,before,out=np.ones_like(before),where=before>0)
        assert (scale>=0.).all() and (scale<=1.+1.e-12).all()
        new=raw*scale
        raw=None
        uniform=pos*new
        discrepancy=np.max(abs(uniform.sum(1,keepdims=True)-after))
        assert discrepancy<1.e-10
        logs.append([float(discrepancy),before.sum(),after.sum(),abs(uniform-targeted).sum()/2])
        return move(ell,phi,goal,angle,new,ret)
    with patch.object(c,'response',record),patch.object(c.old,'regulate',equal):
        z=c.simulate('contact',10000,radius,groups,quantiles=True)
    assert len(logs)==720 and raw is None
    if radius==60:
        for j in range(len(groups)):
            sl=slice(8*j,8*j+8)
            a=z['touched'][:,sl].any((1,2))
            stop=a.argmax()+1 if a.any() else 721
            np.testing.assert_array_equal(z['tips'][:stop,sl],previous[:stop,sl])
    n=len(groups)*8
    e,p,q,w=np.array(logs).T
    assert max(float(z['competition_error']),float(z['mass_error']))<1.e-8
    # Actual approved needs are downstream of the redistribution.
    np.testing.assert_allclose(q,z['original'][:,:,:6].sum((1,2)),atol=1.e-9,rtol=0)
    audit=dict(stage=stage,radius=radius,cells=n,max_error=e.max(),proposed_um=p.sum(),
        regulated_um=q.sum(),reallocated_um=w.sum(),resource_error=float(z['competition_error']))
    rows=sel+list(measure(z,"uniform",groups,radius))
    print(audit,flush=True)
    return rows,audit

def summarize(rows):
    out=[];effects=[]
    for radius in (60,40):
        groups=tuple(c.FIRST)+(tuple(c.FRESH) if radius==60 else ())
        values={}
        for case in ('selective','uniform'):
            r=[x for x in rows if int(x['radius'])==radius and x['case']==case]
            assert [(int(x['group']),int(x['cell'])) for x in r]==[(g,i) for g in groups for i in range(1,9)]
            v={k:np.array([float(x[k]) for x in r]) for k in list(r[0])[4:]}
            values[case]=v
            out.append(dict(radius=radius,case=case,n=len(r),**{k:(a.mean() if k in ('dwell','rmst60') else int(a.sum())) for k,a in v.items()}))
        for k in v:
            a,b=values['selective'][k],values['uniform'][k]
            delta=(a-b).reshape(-1,8).mean(1)
            lo,hi=interval(delta)
            effects.append(dict(radius=radius,metric=k,selective_minus_uniform=delta.mean(),
                                low=lo,high=hi,higher=int((a>b).sum()),lower=int((a<b).sum())))
    save('summary',out)
    save('effects',effects)
    print(*out,sep='\n')

if __name__=='__main__':
    if '--tables-only' in sys.argv:
        rows=read('uniform_cells')
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            res=list(pool.map(experiment,['freshpairs','paired','radius']))
        rows=[r for batch,a in (res[1],res[0],res[2]) for r in batch]
        save('cells',rows)
        save('audit',[a for b,a in res])
    summarize(rows)

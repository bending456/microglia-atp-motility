"""Post hoc challenge within each fitted declining motor at 60 um.
Recompute the effect of increasing dose on 9-min paths and 60-min arrival.
Use the first complete 9 min because the earliest observed contact is 9.5 min.
No recalibration, simulator imports or new simulation. Python 3 and NumPy.
"""
from pathlib import Path
import numpy as np
import csv
MODEL=Path(__file__).resolve().parents[1]
OUT=MODEL/'results/leader_review'
OUT.mkdir(parents=True,exist_ok=True)
HERE=OUT
Z=MODEL/'results/priority60/tracks'
def write(name,records):
    with (HERE/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader();w.writerows(records)
rows=[];by={}
for k in ('pause11','spare11','slow10'):
    for arm in ('off','on'):
        for dose in (1000,10000):
            with np.load(Z/f'{k}_{arm}_{dose}.npz') as z:
                ids=np.flatnonzero(z['radii']==60)
                assert len(ids)==1
                sl=slice(ids[0],None,len(z['radii']))
                paths=z['tips'][sl]
                winners=z['ranks'][sl]
                for g,x,winner in zip(z['groups'],paths,winners,strict=True):
                    near=np.linalg.norm(x,axis=-1).min(-1)
                    hit=near<=2
                    assert not hit[:109].any()
                    t=np.where(hit.any(0),hit.argmax(0)/12,60)
                    disp=np.linalg.norm(np.diff(x[:109],axis=0),axis=-1)
                    moved=disp[winner[:108][...,None]==np.arange(6)].sum()
                    assert (winner[:108]>=0).all()
                    rec=dict(key=k,arm=arm,dose=int(dose),group=int(g),
                        first_min=np.flatnonzero(hit.any(1))[0]/12 if hit.any() else float('inf'),
                        speed20=np.linalg.norm(np.diff(x[:109:4],axis=0),axis=-1).sum()/(9*48),
                        speed5=disp.sum()/(9*48),leader_share=moved/disp.sum(),
                        leader_speed5=moved/(9*8),advance9=(near[0]-near[108]).mean(),
                        observed_contact=int(hit.any(0).sum()),joint=int(hit.all(1).any()),
                        restricted_time=t.mean())
                    rows.append(rec);by[(k,arm,dose,int(g))]=rec
write('dose_by_preparation.csv',rows)
out=[]
print('First contact across all combinations', min(x['first_min'] for x in rows))
for k in ('pause11','spare11','slow10'):
    for metric in ('speed20','speed5','leader_share','leader_speed5','advance9','observed_contact','joint','restricted_time'):
        def values(a,d):
            return np.array([by[k,a,d,g][metric] for g in range(245,253)])
        low=values('on',1000);high=values('on',10000)
        low0=values('off',1000);high0=values('off',10000)
        diff=high-low
        did=(high0-low0)-diff
        r=dict(key=k,metric=metric,on_1=low.mean(),on_10=high.mean(),off_1=low0.mean(),off_10=high0.mean(),
               on_diff=diff.mean(),on_min=diff.min(),on_max=diff.max(),on_positive=int((diff>0).sum()),
               on_negative=int((diff<0).sum()),off_change_minus_on_change=did.mean(),
               contrast_min=did.min(),contrast_max=did.max(),contrast_positive=int((did>0).sum()))
        out.append(r)
        print(k,metric,*[round(float(x),3) for x in list(r.values())[2:]])
write('dose_contrasts.csv',out)

"""Exploratory matched 40 um test. Run after preparing the field as in the main study."""
from pathlib import Path
import csv,sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]/'model'/'tools'))
import contact as c
from ramified_geometry import endpoints
from membrane_compare_analysis import interval

CASES=('both','anchor','broadcast','contact')
def simulate(case):
    z=c.simulate(case,10000,40,c.FIRST,quantiles=True)
    assert float(z['competition_error'])<1e-8 and float(z['mass_error'])<1e-8
    pos=z['tips']
    offset=pos-z['soma'][:,None]
    d=z['length']
    _,branch=endpoints(offset,d,z['angle'])
    primary=np.linalg.norm(pos,axis=-1)<=2.
    daughter=(d>0)&(np.linalg.norm(z['soma'][:,None]+branch,axis=-1)<=2.)
    hit=primary|daughter
    if 'touched' in z:
        np.testing.assert_array_equal(z['touched'],hit[:-1])
    length=np.linalg.norm(offset,axis=-1)
    gain=length-length[0]
    ok=(gain>=5.-1.e-8)&(gain-np.sort(gain,axis=-1)[:,:,-2:-1]>=2.-1.e-8)
    rows=[]
    for i in range(64):
        touched=hit[:,i].any(1)
        t=np.argmax(touched) if touched.any() else 721
        lost=(np.logical_or.accumulate(touched)&~touched).any()
        rows.append(dict(case=case,group=c.FIRST[i//8],cell=i%8+1,
                  **{'held'+str(k):int(ok[96:12*k+1,i].all(0).any()) for k in (10,30,60)},
                  hit60=int(touched.any()),at60=int(touched[-1]),rmst60=min(720,t)/12.,
                  lost=int(lost),multi=int((hit[:,i].sum(1)>1).any()),
                  dwell=touched[:-1].sum()/12.,daughter=int(daughter[:,i].any())))
    return rows

def write(name,rows):
    with (HERE/('radius_'+name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def summarize(rows):
    totals=[]
    contrasts=[]
    for k in CASES:
        sub=[r for r in rows if r['case']==k]
        assert [(int(r['group']),int(r['cell'])) for r in sub]==[(g,i) for g in c.FIRST for i in range(1,9)]
        metrics=list(rows[0])[3:]
        totals.append(dict(case=k,**{m:(np.mean([float(r[m]) for r in sub]) if m in ('dwell','rmst60')
                              else sum(int(r[m]) for r in sub)) for m in metrics}))
    for a,b in [('contact','both'),('anchor','both'),('broadcast','both'),('contact','broadcast'),('contact','anchor')]:
        for metric in metrics:
            def cell(k):
                return np.array([float(r[metric]) for r in rows if r['case']==k]).reshape(8,8)
            delta=(cell(a)-cell(b)).mean(1)
            l,h=interval(delta)
            contrasts.append(dict(test=a,reference=b,metric=metric,difference=delta.mean(),low=l,high=h))
    write('summary',totals)
    write('effects',contrasts)
    print(*totals,sep='\n')
if __name__=='__main__':
    if '--tables-only' in sys.argv:
        with (HERE/'radius_cells.csv').open(encoding='utf8') as f:
            rows=list(csv.DictReader(f))
    else:
        with ProcessPoolExecutor(max_workers=2) as pool:
            rows=[r for group in pool.map(simulate,CASES) for r in group]
        write('cells',rows)
    summarize(rows)

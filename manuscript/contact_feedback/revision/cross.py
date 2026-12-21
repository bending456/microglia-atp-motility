"""Separate nominal concentration and distance in matched preparations 245-252.
Run this script without arguments to summarise the included input files.
With --simulate DIRECTORY it also computes the two missing combinations.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, csv, argparse
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experimental_comparison'))
from joint import limits,save

def read(folder):
    with (folder/'recycling_cells.csv').open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def summarize(data,dest):
    out=[]
    for dose in (3000,10000):
        for radius in (40,60):
            for mode in ('rest','half','local','off'):
                subset=sorted([r for r in data if int(r['group'])<253 and int(r['dose_um'])==dose and int(r['radius_um'])==radius and r['mode']==mode],key=lambda r:(int(r['group']),int(r['cell'])))
                assert [(int(r['group']),int(r['cell'])) for r in subset]==[(i,j) for i in range(245,253) for j in range(1,9)]
                v=lambda k:np.array([float(r[k]) for r in subset])
                time=v('minute_capped')
                if mode=='rest': standard=time
                diff=time-standard
                lo,hi=limits(diff.reshape(8,8).mean(1))
                row=dict(dose_um=dose,radius_um=radius,mode=mode,n=len(time),mean_min=time.mean(),change_min=diff.mean(),lo=lo,hi=hi,
                    hit30=sum(time<=30),hit60=sum(v('first_step')<=720),held60=int(sum(v('held60'))),density60=v('density60').mean(),
                    more_dilute60=sum((v('density60')<1)&(v('amount60')>1)))
                out.append(row)
                print(dose,radius,mode,*[round(row[k],3) for k in ('mean_min','change_min','lo','hi','density60')],row['held60'])
    save(dest,'cross_summary.csv',out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=HERE/'runs')
    p.add_argument('--crossed',type=Path,default=HERE/'crossed')
    p.add_argument('--simulate',type=Path)
    p.add_argument('--output',type=Path,default=HERE)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.simulate:
        from recycle import run,prepare,MODES,contact
        a.crossed=a.simulate
        a.crossed.mkdir(parents=True,exist_ok=False)
        jobs=[]
        for dose,radius in [(10000,40),(3000,60)]:
            prepare((dose,100))
            jobs.extend((mode,dose,radius,tuple(contact.FIRST),'cross'+str(radius)) for mode in MODES)
        records,meta=[],[]
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for cells,log in pool.map(run,jobs):
                records.extend(cells)
                meta.append(log)
        for r in [40,60]:
            assert len({m['start_sha256'] for m in meta if m['radius_um']==r})==1
        save(a.crossed,'recycling_cells.csv',records)
        save(a.crossed,'recycling_audit.csv',meta)
    audit=[]
    for folder in [a.crossed,a.base]:
        with (folder/'recycling_audit.csv').open(encoding='utf8') as f:
            audit.extend(list(csv.DictReader(f)))
    assert len(audit)==20 and max(float(r['mass_error']) for r in audit)<1.e-8
    for r in ['40','60']:
        assert len({m['start_sha256'] for m in audit if m['radius_um']==r and m['cohort']!='second'})==1
    a.output.mkdir(exist_ok=True,parents=True)
    summarize(read(a.base)+read(a.crossed),a.output)


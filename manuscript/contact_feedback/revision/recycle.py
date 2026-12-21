"""Exploratory return-state experiments in the full contact model.

Run from the project or an extraction of the supporting archive. No files
from the contact campaign are altered. Python 3.11, NumPy, SciPy, C99.
"""
import argparse, csv, os, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from contextlib import nullcontext
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
HERE=Path(__file__).resolve().parent
MODEL=HERE.parents[2]/'model'
sys.path.insert(0,str(MODEL/'tools'))
import contact
from ramified_geometry import endpoints
import ramified_signal as tree
from armca_signal import ArmSignal
from priority60_fields import prepare

MODES=('rest','half','local','off')
def variant(mode):
    # The compiled tree uses the same cycle() for unbranched and branched cells.
    # In each site's implicit exchange step incoming amount and pool are unchanged.
    if mode in ('rest','off'):
        return tree.library(), 'standard'
    assert mode in ('local','half')
    base=(MODEL/'tools/emergence_signal.c').read_text(encoding='utf8')
    marker="double incoming=rate*site[i]*(*pool)/reserve;"
    assert base.count(marker)==base.count('incoming*rest[s]')==1
    replace=marker+"""
        if(states==4) {
            double *a=pop+i*NSPEC;
            const double total_here=a[0]+a[1]+a[2]+a[3], alpha=ALPHA;
            for(int s=0;s<4;s++){
                double preference=alpha*rest[s]+(1.-alpha)*a[s]/total_here;
                a[s]=(a[s]+incoming*preference)/(1.+rate);
            }
            continue;
        }""".replace('ALPHA','0.' if mode=='local' else '0.5')
    source=base.replace(marker,replace).encode('utf8')
    with tempfile.TemporaryDirectory() as folder:
        tmp=Path(folder)
        for name in tree.SOURCES:
            (tmp/name).write_bytes(source if name=='emergence_signal.c' else (MODEL/'tools'/name).read_bytes())
        with patch.object(tree,'__file__',str(tmp/'ramified_signal.py')):
            dll=tree.library.__wrapped__()
    return dll,sha256(source).hexdigest()

def run(job):
    mode,dose,radius,groups,stage=job
    tic=time.monotonic()
    dll,special=variant(mode)
    initial=ArmSignal.__init__
    step=ArmSignal.__call__
    seen=[]
    snaps=[]
    def init(signal,*args,**kwargs):
        initial(signal,*args,**kwargs)
        if mode=='off': signal.parameters[3]=0.
        signal.branch_step=dll.ramified_step
        seen.append(signal)
        record(signal)
    def record(signal):
        ix=tree.TIPS[1:7]
        pop=signal.pop[:,ix,:4]
        area=signal.area[:,ix]
        amount=pop.sum(-1)
        responsive=pop[:,:,:2].sum(-1)/amount
        snaps.append(np.stack((area,amount,amount/area,responsive),axis=2).copy())
    calls=0
    def advance(signal,*args,**kwargs):
        nonlocal calls
        res=step(signal,*args,**kwargs)
        calls+=1
        if calls in (120,720): record(signal)
        return res
    with patch.object(ArmSignal,'__init__',init),patch.object(ArmSignal,'__call__',advance):
        z=contact.simulate('contact',dose,radius,groups,quantiles=True)
    assert len(seen)==1 and calls==720 and seen[0].mass_error<1.e-8
    tip=z['tips']
    body=z['soma']
    shaft=tip-body[:,None,:]
    n=body.shape[0]
    assert tip.shape==(721,8*len(groups),6,2)
    _,daughter=endpoints(shaft,z['length'],z['angle'])
    near=np.linalg.norm(tip[0],axis=-1).argmin(1)
    idx=np.arange(n)
    hit=((np.linalg.norm(tip,axis=-1)<=2+1.e-8)|
          ((z['length']>0)&(np.linalg.norm(daughter+body[:,None,:],axis=-1)<=2+1.e-8))).any(-1)
    first=np.where(hit.any(0),hit.argmax(0),721)
    length=np.linalg.norm(shaft,axis=-1)
    change=length-length[:1]
    candidate=change[96].argmax(-1)
    gain=change[:,idx,candidate]
    gap=gain-np.partition(change,-2,axis=-1)[...,-2]
    # Once overtaken, the candidate can no longer beat the second largest gain.
    ok=(gain>=5.-1.e-8)&(gap>=2.-1.e-8)
    held=[ok[96:12*t+1].all(0) for t in (10,30,60)]
    orient=np.sum(shaft[0]*-body[:,None,:],axis=-1)>0
    toward=(change[240]*orient).sum(1)/orient.sum(1)
    away=(change[240]*~orient).sum(1)/(~orient).sum(1)
    rows=[]
    for i in range(n):
        row=dict(mode=mode,dose_um=dose,radius_um=radius,group=groups[i//8],cell=i%8+1,
                 first_step=int(first[i]),minute_capped=min(720,int(first[i]))/12,
                 held10=int(held[0][i]),held30=int(held[1][i]),held60=int(held[2][i]),
                 near=int(near[i]+1),candidate=int(candidate[i]+1),toward20=toward[i],away20=away[i])
        for t,snap in zip(('10','60'),snaps[1:]):
            a0=snaps[0][i,near[i]]
            a=snap[i,near[i]]
            row.update({'area'+t:a[0]/a0[0],'amount'+t:a[1]/a0[1],
                        'density'+t:a[2]/a0[2],'responsive'+t:a[3]})
        rows.append(row)
    print(dose,stage,mode,'n',n,'hits30/60',sum(first<=360),sum(first<=720),
          'capped mean',np.minimum(first,720).mean()/12,'held',*[int(x.sum()) for x in held],
          'mass error',seen[0].mass_error,'time',round(time.monotonic()-tic,1),flush=True)
    meta=dict(dose_um=dose,radius_um=radius,cohort=stage,mode=mode,mass_error=seen[0].mass_error,
        start_sha256=sha256(b''.join(np.ascontiguousarray(x).tobytes() for x in (body,tip[0],z['caps'],z['expr']))).hexdigest(),
        patch_sha256=special,trajectory_sha256=sha256(tip.tobytes()).hexdigest())
    return rows,meta

def save(file,rows):
    with file.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--pilot',action='store_true')
    opt=p.parse_args()
    opt.output.mkdir(exist_ok=False,parents=True)
    tasks=[]
    for dose,radius,groups,stage in [(10000,60,contact.FIRST,'first'),(10000,60,contact.FRESH,'second'),(3000,40,contact.FIRST,'short')]:
        if opt.pilot and stage!='first': continue
        prepare((dose,100))
        for mode in MODES: tasks.append((mode,dose,radius,tuple(groups),stage))
    rows,log=[],[]
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        for new,meta in pool.map(run,tasks):
            rows.extend(new)
            log.append(meta)
    for stage in set(m['cohort'] for m in log):
        assert len(set(m['start_sha256'] for m in log if m['cohort']==stage))==1
    save(opt.output/'recycling_cells.csv',rows)
    save(opt.output/'recycling_audit.csv',log)


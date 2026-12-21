"""Record the first preparation of each 64-cell experiment in the P2Y12 supplement.
Usage: python record.py path/to/extracted/supplement path/to/output
Requires the model dependencies and compiler described in the supplement.
"""
import os,sys,csv,json,hashlib,importlib.util
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
root=Path(sys.argv[1]).resolve()
dest=Path(sys.argv[2]).resolve()
rev=root/'manuscript/contact_feedback/revision'
sys.path[:0]=[str(root),str(rev)]
os.chdir(root)
import reproduce,recycle
def run(job):
    # Add read-only snapshots to the supplied simulation wrapper. No change to equations or seeds.
    text=(rev/'recycle.py').read_text(encoding='utf8')
    text=text.replace('    snaps=[]','    snaps=[]\n    samples=[]')
    text=text.replace('        snaps.append(np.stack','        if calls%6==0: samples.append(np.stack((area,amount,amount/area,responsive),axis=2).copy())\n        if calls not in (0,120,720):return\n        snaps.append(np.stack')
    text=text.replace('if calls in (120,720): record(signal)','if calls%6==0: record(signal)')
    text=text.replace('    return rows,meta','    return rows,meta,z,np.array(samples)')
    g=dict(__file__=str(rev/'recycle.py'),__name__='observer')
    exec(compile(text,'recycle.py','exec'),g)
    mode,dose,radius,groups,stage=job
    rows,meta,z,samples=g['run'](job)
    path=rev/('crossed' if stage.startswith('cross') else 'runs')
    with open(path/'recycling_audit.csv',encoding='utf8') as f:
        audit=next(r for r in csv.DictReader(f) if r['mode']==mode and r['cohort']==stage)
    assert audit['trajectory_sha256']==meta['trajectory_sha256'],(job,audit['trajectory_sha256'],meta['trajectory_sha256'])
    with open(path/'recycling_cells.csv',encoding='utf8') as f:
        saved=[r for r in csv.DictReader(f) if r['mode']==mode and int(r['dose_um'])==dose and int(r['radius_um'])==radius and int(r['group'])<253]
    assert len(saved)==len(rows)==64
    for r,t in zip(rows,saved):
        assert all(r[k]==v if k=='mode' else abs(float(r[k])-float(v))<1.e-8 for k,v in t.items())
    tip=z['tips'][::6,:8]
    soma=z['soma'][:8]
    L=z['length'][::6,:8]
    base,daughter=g['endpoints'](tip-soma[:,None,:],L,z['angle'][::6,:8])
    assert samples.shape==(121,64,6,4)
    cells=[]
    for i in range(8):
        rec=rows[i]
        # Use the original coordinate system. Origin is the ATP source.
        frames=[]
        for k in range(121):
            arms=[]
            for a in range(6):
                v=samples[k,i,a]
                pos=tip[k,i,a]
                arm=[round(float(x),2) for x in pos]
                arm += [round(float(v[2]/samples[0,i,a,2]),3),round(float(v[3]),3)]
                if L[k,i,a]>0:arm += [round(float(x),2) for x in (daughter[k,i,a]+soma[i])]
                arms.append(arm)
            j=int(rec['near'])-1
            frames.append([arms,round(float(samples[k,i,j,0]/samples[0,i,j,0]),3),round(float(samples[k,i,j,1]/samples[0,i,j,1]),3)])
        cells.append(dict(soma=np.round(soma[i],4).tolist(),near=int(rec['near'])-1,hit=int(rec['first_step']),frames=frames))
    slug=str(dose//1000)+'-'+str(radius)+'-'+mode
    doc=dict(cells=cells,groupMean=round(float(np.mean([r['minute_capped'] for r in rows])),4),hits=sum(r['first_step']<=720 for r in rows),held=sum(r['held60'] for r in rows),hash=meta['trajectory_sha256'])
    (dest/(slug+'.json')).write_text(json.dumps(doc,separators=(',',':')),encoding='utf8')
    return slug
if __name__=='__main__':
    dest.mkdir(exist_ok=True,parents=True)
    reproduce.compiler(root/'model')
    jobs=[]
    for d,r,s in [(10000,60,'first'),(3000,40,'short'),(3000,60,'cross60'),(10000,40,'cross40')]:
        recycle.prepare((d,100))
        jobs.extend((m,d,r,tuple(recycle.contact.FIRST),s) for m in recycle.MODES)
    with ProcessPoolExecutor(3) as pool:
        print(list(pool.map(run,jobs)))


"""Run the preactivated controls with a 30 s average of P2Y12 directional cues."""
from run_receptor import (ROOT, OUT, PAIRS, tip_speed_params, projected_params, MorphoTissueParams,
                          ReceptorField, simulate_morpho, source_id)
from time_average import Integrated
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import hashlib
import time
import numpy as np

EXTRA=('tools/transfer_cue.py','group_migration/time_average.py')
TASKS=[f'avg_{m}_{s}_{mode}' for m,s in PAIRS for mode in ('intact','block')]


def transfer_id():
    h=hashlib.sha256(source_id().encode())
    for name in EXTRA:
        h.update((ROOT/name).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def run(job,dest,rerun):
    path=dest/(job+'.npz')
    if path.exists() and not rerun:
        with np.load(path) as d:
            assert d['job']==job and d['fingerprint']==transfer_id()
        return 'Existing '+job
    _,m,s,mode=job.split('_')
    started=time.monotonic()
    print('Starting',job,flush=True)
    mp=tip_speed_params()
    mo=projected_params(w_rep=2.,init_phen=2)
    if mode=='block':
        mo.eA=(0.,)*3
    tp=MorphoTissueParams(seed_tissue=int(m))
    field=ReceptorField(tp,Integrated(mp,mo,int(s),tau=30.))
    d=simulate_morpho(n_cells=40,T=10800.,seed=int(s),tp=tp,mp=mp,mo=mo,field=field,
                      save_every=60.,field_every=120.,fast_jacobian=True)
    np.testing.assert_array_equal(d['t'],60.*np.arange(181))
    assert all(np.isfinite(v).all() for v in d.values())
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,job=job,fingerprint=transfer_id(),**{k:d[k] for k in
        ('t','soma','phen','CIvec','Ptip','cAMPfold','ADP_soma','Ado_soma','TNF_soma','e12','eA','D','obst')})
    tmp.replace(path)
    x=d['soma'][:,:,0]
    return f'{job} completed in {time.monotonic()-started:.0f} s, retreat {(x[-1]-x[0]).mean():.3f}'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=OUT/'runs')
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--rerun',action='store_true')
    p.add_argument('--ids',nargs='+',type=int,choices=range(len(TASKS)),default=range(len(TASKS)))
    a=p.parse_args()
    a.dest.mkdir(exist_ok=True,parents=True)
    print(transfer_id(),len(a.ids),flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results=[pool.submit(run,TASKS[i],a.dest,a.rerun) for i in dict.fromkeys(a.ids)]
        for f in as_completed(results):
            print(f.result(),flush=True)

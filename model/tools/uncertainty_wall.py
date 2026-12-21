"""Full, coupled 40-cell stress tests. Save the small per-cell traces for reuse."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import sys
import numpy as np
from uncertainty_design import OUT, ROOT, design, mig, morph, save, NOMINAL
sys.path.insert(0,str(ROOT/'group_migration'))
from morpho import simulate_morpho, MorphoTissueParams

CHECKS = design(16,seed=34127)
STORE = OUT/'coupled'
BASE = ROOT/'results/calibration/spatial/calibrated/morphology/2.npz'


def path(i):
    return STORE/f'wall_{i:02d}.npz'


def run(i, p):
    print('Starting full wall', i, flush=True)
    tp = MorphoTissueParams(**{k:p[k] for k in ('V73','k_ado','Vbg_adp')})
    d = simulate_morpho(n_cells=40,T=10800.,seed=2,mp=mig(p),mo=morph(p,True),
                        tp=tp,save_every=60.,field_every=120.,fast_jacobian=True)
    with np.load(BASE) as ref:
        np.testing.assert_array_equal(d['soma'][0],ref['soma'][0])
        np.testing.assert_array_equal(d['D'],ref['D'])
        np.testing.assert_array_equal(d['obst'],ref['obst'])
    assert all(np.isfinite(v).all() for v in d.values())
    tmp = path(i).with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**{k:d[k] for k in ('t','soma','CIvec','phen','ADP_soma','Ado_soma')},
                        keys=list(p), values=list(p.values()))
    tmp.replace(path(i))
    return i


def describe(d):
    np.testing.assert_array_equal(d['t'], np.arange(181)*60.)
    x = d['soma'][:,:,0]
    middle = (x[0]>=100)&(x[0]<250)
    result = {}
    for suffix,mask in (('all',np.ones(40,bool)),('middle',middle)):
        for t in (60,180):
            delta = x[0,mask]-x[t,mask]
            result[f'progress_{suffix}_{t}'] = delta.mean()
            result[f'away_{suffix}_{t}'] = (delta<0).sum()
            result[f'CI_{suffix}_{t}'] = -d['CIvec'][1:t+1,mask,0].mean()
    return result


def summarize():
    rows = []
    for i,p in enumerate(CHECKS):
        if path(i).exists():
            with np.load(path(i)) as d:
                assert dict(zip(d['keys'],d['values']))==p
                rows.append(dict(id=i, **p, **describe(d)))
    if rows:
        save('coupled_wall',rows)
        print(len(rows),'complete, mean retreat in',sum(r['progress_all_180']<0 for r in rows),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=4)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--summarize',action='store_true')
    group.add_argument('--rerun',action='store_true',help='Resimulate even if the compact archives are present')
    args=parser.parse_args()
    STORE.mkdir(parents=True,exist_ok=True)
    if not args.summarize:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run,i,p) for i,p in enumerate(CHECKS) if args.rerun or not path(i).exists()]
            for done in as_completed(jobs):
                print('Completed wall',done.result(),flush=True)
                summarize()
    summarize()

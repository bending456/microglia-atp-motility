"""Independent BDF batches for the projected process model, no C compiler needed."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import sys
import time

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import run_focal as focal
from morpho import MorphParams, MorphoTissueParams, simulate_morpho, projected_params
from migration_model import calibrated_params, tip_speed_params
import tnf_scenarios as lesion

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/mechanics'
RADII = (25,30,35,40,45,50,55,60)
SEEDS = (1,2,3)
WALL = [(7,2),(7,1),(7,3),(8,2),(9,2)]
FILES = (
    'tools/run_mechanics.py','tools/run_focal.py','group_migration/morpho.py',
    'group_migration/tnf_scenarios.py','group_migration/group_model.py',
    'group_migration/tissue2d.py','migration/migration_model.py','migration/sensing_fit.json',
    'migration/vendor/ca_cascade.py','migration/vendor/ca_params.json',
    'migration/vendor/fitted_params.json','migration/vendor/p2x_markov.py'
)


@lru_cache(None)
def fingerprint():
    h = hashlib.sha256()
    for name in FILES:
        h.update(name.encode()+b'\0'+(ROOT/name).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def jobs():
    return {
        'primary': [f'wall_7_2_{mode}' for mode in ('intact','block')]+['ramified'],
        'cells': [f'wall_7_{s}_{mode}' for s in (1,3) for mode in ('intact','block')],
        'maps': [f'wall_{m}_2_{mode}' for m in (8,9) for mode in ('intact','block')],
        'tnf': [f'tnf_{i}' for i in range(4)],
        'focal': [f'arm_{mode}_{r}_{s}' for r in RADII for s in SEEDS for mode in ('legacy','new')],
        'controls': [f'arm_{mode}_40_{s}' for s in SEEDS for mode in ('KO','uniform','PI3K','straight')],
        'crosscheck': ['arm_new_40_2'],
        'step': [f'arm_fine_{r}_2' for r in (30,40,50,60)],
        'mixed': [f'arm_{mode}_0_{s}' for s in SEEDS for mode in ('legacy','new')],
        'ablate': [f'wall_7_2_{mode}' for mode in ('expression','motion')],
    }


def positions(radius):
    # Mixed ring. Exactly one cell on each radius. Fixed angles avoid overlap.
    rr = radius or np.array(RADII)[:,None]
    return focal.CENTER + (focal.SOMA-focal.CENTER)*(rr/40.)


def arm(mode, radius, seed):
    old = mode == 'legacy'
    mo = (MorphParams if old else projected_params)(allow_transitions=False,tnf_on=False)
    mp = (calibrated_params if old else tip_speed_params)(
        w_p2y12=float(mode!='KO'), pi3k_block=float(mode=='PI3K'))
    if mode == 'straight':
        mo.kappa_phi = 0.
    dt = 2.5 if mode=='fine' else 5.
    soma = positions(radius)
    d = simulate_morpho(n_cells=8, T=1800., dt=dt, seed=seed, mp=mp, mo=mo,
                        tp=focal.TISSUE, field=focal.FocalField(mode=='uniform'),
                        initial_soma=soma, save_every=5., field_every=1800., fast_jacobian=True)
    np.testing.assert_array_equal(d['soma'],np.broadcast_to(soma,d['soma'].shape))
    np.testing.assert_array_equal(d['t'],np.arange(361)*5.)
    assert not d['phen'].any() and not d['Q'].any()
    assert np.isfinite(d['tips']).all() and d['ell'].max() <= mo.ell_max[0]+1e-8
    assert d['ell'].sum(axis=2).max() <= mo.ell0[0]*mo.K*mo.Ltot_fac+1e-7
    # Score in double precision. Store all unrounded trajectories.
    return dict(t=d['t'], soma=soma-focal.CENTER, tips=d['tips']-focal.CENTER)


def tissue(job):
    mo = projected_params()
    duration, stride, fields = 10800., 60., 120.
    tp = MorphoTissueParams()
    seed = 2
    if job.startswith('wall'):
        _,t,s,mode = job.split('_')
        seed = int(s)
        tp = MorphoTissueParams(seed_tissue=int(t))
        mo = projected_params(init_phen=2)
        if mode == 'block':
            mo.eA = (0.,)*3
        elif mode == 'expression':
            mo = MorphParams(init_phen=2,e12=mo.e12,eA=mo.eA)
        elif mode == 'motion':
            mo = projected_params(init_phen=2,e12=MorphParams().e12,eA=MorphParams().eA)
        else:
            assert mode == 'intact'
    elif job.startswith('tnf'):
        tp = lesion.TP
        mo = projected_params(**list(lesion.SCEN.values())[int(job[-1])])
        duration, stride, fields = 18000., 120., 300.
    else:
        assert job == 'ramified'
    d = simulate_morpho(n_cells=40,T=duration,seed=seed,tp=tp,mo=mo,mp=tip_speed_params(),
                        save_every=stride,field_every=fields,fast_jacobian=True)
    np.testing.assert_array_equal(d['t'],np.arange(0.,duration+stride,stride))
    assert all(np.isfinite(a).all() for a in d.values())
    return {k:d[k] for k in ('t','soma','phen','CIvec','Ptip','cAMPfold','ADP_soma',
                              'Ado_soma','TNF_soma','s4','events','e12','eA','D','obst')} | {
                                  'mean_length': d['ell'].mean(axis=2)}


def simulate(job, dest, rerun):
    path = dest/(job+'.npz')
    if path.exists() and not rerun:
        with np.load(path) as data:
            if str(data['fingerprint'])!=fingerprint() or str(data['job'])!=job:
                raise ValueError('Stale archive '+str(path))
        return 'Existing '+job
    start = time.monotonic()
    print('Starting',job,flush=True)
    if job.startswith('arm'):
        _,mode,r,s = job.split('_')
        data = arm(mode,int(r),int(s))
    else:
        data = tissue(job)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,job=job,fingerprint=fingerprint(),**data)
    tmp.replace(path)
    if job.startswith('arm'):
        count = (np.linalg.norm(data['tips'],axis=-1)<=2.).any(axis=-1).sum(axis=-1)
        result = f"peak {count.max()} late {count[-120:].mean():.3f}"
    else:
        x = data['soma'][:,:,0]
        result = f"mean retreat {(x[-1]-x[0]).mean():.3f}"
    return f"{job} completed in {time.monotonic()-start:.0f} s, {result}"


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('groups',nargs='+',choices=jobs())
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--dest',type=Path,default=OUT/'runs')
    parser.add_argument('--rerun',action='store_true')
    args = parser.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    tasks = list(dict.fromkeys(j for g in args.groups for j in jobs()[g]))
    print(fingerprint(),len(tasks),'runs',flush=True)
    if args.workers == 1:
        for task in tasks:
            print(simulate(task,args.dest,args.rerun),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending = [pool.submit(simulate,j,args.dest,args.rerun) for j in tasks]
            for future in as_completed(pending):
                print(future.result(),flush=True)

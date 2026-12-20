"""Receptor-patch BDF runs. Each result is independent and resumable."""
from run_mechanics import (ROOT, WALL, RADII, SEEDS, focal, positions, lesion, projected_params,
                           simulate_morpho, MorphoTissueParams, tip_speed_params, fingerprint)
from receptor_field import ReceptorField, PatchSensor, Patches
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from pathlib import Path
import time
import numpy as np

OUT = ROOT/'results/receptor'
PAIRS = WALL+[(10,4),(11,5),(12,6)]
DOSES = (100,1000,3000,10000)
FILES = ('tools/run_receptor.py','group_migration/receptor_field.py')


def source_id():
    h = hashlib.sha256(fingerprint().encode())
    for name in FILES:
        h.update((ROOT/name).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


class PointField:
    """Prescribed source with a flat core, locally sampled without derivatives."""
    def __init__(self,sensor,dose=100.,ratio=.30,uniform=False):
        self.sensor,self.dose,self.ratio,self.uniform = sensor,dose,ratio,uniform
        self.obst = []
        tp = focal.TISSUE
        self.x,self.y = (np.arange(0,L+tp.dx,tp.dx) for L in (tp.Lx,tp.Ly))
        grid = np.stack(np.meshgrid(self.x,self.y,indexing='ij'),axis=-1)
        self.A,self.B,self.N,self.T = self.concentrations(grid)
        self.D = np.zeros_like(self.A)

    def concentrations(self,pts):
        r = np.linalg.norm(pts-focal.CENTER,axis=-1)
        a = (self.dose/focal.SOURCE)*focal.atp(np.full_like(r,40.) if self.uniform else r)
        return a,self.ratio*a,np.zeros_like(r),np.zeros_like(r)

    def sample_all(self,pts,w_atp):
        return self.sensor.sample(pts,w_atp,self.concentrations)

    def step(self,*args):
        pass


def groups():
    return {
        'wall':[f'wall_{m}_{s}_{mode}' for m,s in PAIRS for mode in ('intact','block')],
        'ramified':['ramified'],
        'lesion':[f'tnf_{i}' for i in range(4)],
        'focal':[f'arm_main_100_{r}_{s}' for r in RADII for s in SEEDS],
        'mixed':[f'arm_main_100_0_{s}' for s in SEEDS],
        'control':[f'arm_{label}_100_40_{s}' for label in ('KO','PI3K','uniform','straight') for s in SEEDS],
        'dose':[f'arm_main_{dose}_40_{s}' for dose in DOSES[1:] for s in SEEDS],
        'fine':[f'arm_fine_100_{r}_2' for r in (30,40,50,60)],
        'noise':[f'arm_{n}_100_{r}_2' for n in (128,512,8192) for r in (25,40,60)],
        'saturated':[f'arm_{label}_10000_40_2' for label in ('KO','PI3K','uniform','mean')],
    }


def arm(job):
    _,label,dose,r,s=job.split('_')
    dose,r,s=int(dose),int(r),int(s)
    dt = 2.5 if label=='fine' else 5.
    mp = tip_speed_params(w_p2y12=float(label!='KO'),pi3k_block=float(label=='PI3K'))
    mo = projected_params(w_rep=2.,allow_transitions=False,tnf_on=False)
    if label=='straight':
        mo.kappa_phi=0.
    n = None if label=='mean' else int(label) if label.isdigit() else Patches().samples
    sensor = PatchSensor(mp,mo,s,dt,Patches(samples=n))
    soma = positions(r)
    d = simulate_morpho(n_cells=8,T=1800.,dt=dt,seed=s,mp=mp,mo=mo,tp=focal.TISSUE,
                        field=PointField(sensor,dose,uniform=label=='uniform'),
                        initial_soma=soma,save_every=5.,field_every=1800.,fast_jacobian=True)
    np.testing.assert_array_equal(d['soma'],np.broadcast_to(soma,d['soma'].shape))
    np.testing.assert_array_equal(d['t'],np.arange(361)*5.)
    assert not d['phen'].any() and not d['Q'].any()
    assert d['ell'].max()<=60.000001 and d['ell'].sum(axis=2).max()<=240.000001
    return dict(t=d['t'],soma=soma-focal.CENTER,tips=d['tips']-focal.CENTER)


def tissue(job):
    mo = projected_params(w_rep=2.)
    duration, stride, fields = 10800., 60., 120.
    tp = MorphoTissueParams()
    seed = 2
    if job.startswith('wall'):
        _,t,s,mode = job.split('_')
        seed = int(s)
        tp = MorphoTissueParams(seed_tissue=int(t))
        mo = projected_params(init_phen=2,w_rep=2.)
        if mode == 'block':
            mo.eA = (0.,)*3
        else:
            assert mode == 'intact'
    elif job.startswith('tnf'):
        tp = lesion.TP
        mo = projected_params(w_rep=2.,**list(lesion.SCEN.values())[int(job[-1])])
        duration, stride, fields = 18000., 120., 300.
    else:
        assert job == 'ramified'
    sensor = PatchSensor(tip_speed_params(),mo,seed)
    d = simulate_morpho(field=ReceptorField(tp,sensor),n_cells=40,T=duration,seed=seed,tp=tp,mo=mo,mp=tip_speed_params(),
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
            if str(data['fingerprint'])!=source_id() or str(data['job'])!=job:
                raise ValueError('Stale archive '+str(path))
        return 'Existing '+job
    start = time.monotonic()
    print('Starting',job,flush=True)
    if job.startswith('arm'):
        data = arm(job)
    else:
        data = tissue(job)
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,job=job,fingerprint=source_id(),**data)
    tmp.replace(path)
    if job.startswith('arm'):
        count = (np.linalg.norm(data['tips'],axis=-1)<=2.).any(axis=-1).sum(axis=-1)
        result = f"peak {count.max()} late {count[-120:].mean():.3f}"
    else:
        x = data['soma'][:,:,0]
        result = f"mean retreat {(x[-1]-x[0]).mean():.3f}"
    return f"{job} completed in {time.monotonic()-start:.0f} s, {result}"


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('batches',nargs='+',choices=groups())
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--dest',type=Path,default=OUT/'runs')
    p.add_argument('--rerun',action='store_true')
    p.add_argument('--only',nargs='+')
    a=p.parse_args()
    tasks=list(dict.fromkeys(j for batch in a.batches for j in groups()[batch]))
    if a.only:
        assert set(a.only)<=set(tasks)
        tasks=list(dict.fromkeys(a.only))
    print(source_id(),len(tasks),'runs',flush=True)
    a.dest.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        pending=[pool.submit(simulate,j,a.dest,a.rerun) for j in tasks]
        for future in as_completed(pending):
            print(future.result(),flush=True)

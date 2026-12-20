"""Repeat the old paired uncertainty sample around the projected preset."""
from run_mechanics import (OUT, ROOT, RADII, SEEDS, simulate_morpho, projected_params,
                           tip_speed_params, MorphoTissueParams, fingerprint)
import csv
from pathlib import Path
from dataclasses import replace
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from uncertainty_design import NOMINAL, design

DESIGN = design(16,seed=34127)
REF = ROOT/'results/validation/sensitivity'


def save(file,rows):
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open('w',newline='',encoding='utf8') as stream:
        out = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def read(file):
    with file.open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def rebase(p):
    """Same fractional deviations from each preset, including receptor targets."""
    mp,mo = tip_speed_params(),projected_params()
    changed = dict(v_proc_max=mp.v_proc_max, K_pol=mp.K_pol, v_ext_max=mo.v_ext_max,
                   K_a=mo.K_a, e12_A=mo.e12[-1], eA_A=mo.eA[-1])
    return {k:v*changed[k]/NOMINAL[k] if k in changed else v for k,v in p.items()}


def params(p):
    mp = tip_speed_params()
    mo = projected_params()
    mp = replace(mp,**{k:v for k,v in p.items() if k in vars(mp)})
    mo = replace(mo,**{k:v for k,v in p.items() if k in vars(mo)},
                 e12=(*mo.e12[:2],p['e12_A']), eA=(*mo.eA[:2],p['eA_A']))
    return mp,mo


def stress_id():
    h = hashlib.sha256(fingerprint().encode())
    for path in (Path(__file__), ROOT/'tools/uncertainty_design.py'):
        h.update(path.read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def live(i, dest, rerun):
    file = dest/f'stress_{i:02d}.npz'
    p = rebase(DESIGN[i])
    if file.exists() and not rerun:
        with np.load(file) as d:
            assert d['fingerprint']==stress_id() and dict(zip(d['keys'],d['values']))==p
        return i
    mp,mo = params(p)
    tp = MorphoTissueParams(**{k:p[k] for k in ('V73','Vbg_adp','k_ado')})
    print('Starting stress',i,flush=True)
    d = simulate_morpho(n_cells=40,T=10800.,seed=2,tp=tp,mo=replace(mo,init_phen=2),mp=mp,
                        save_every=60.,field_every=120.,fast_jacobian=True)
    np.testing.assert_array_equal(d['t'],np.arange(181)*60.)
    assert all(np.isfinite(a).all() for a in d.values())
    tmp = file.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,fingerprint=stress_id(),job=i,keys=list(p),values=list(p.values()),
                        **{k:d[k] for k in ('t','soma','phen','CIvec','ADP_soma','Ado_soma')})
    tmp.replace(file)
    return i


def contact(nearest):
    count = (nearest<=2.).sum(axis=1)
    return dict(peak=count.max(),late=count[-120:].mean(),
                late_full=(count[-120:]==8).mean(),gap=nearest[-120:].mean())


def focal():
    from arm_screen import screen, baseline
    from tip_screen import batch
    from uncertainty_tip import FIELDS
    folder=OUT/'sensitivity'
    pairs=[(r,s) for r in RADII for s in SEEDS]
    more=[(r,s) for r in RADII for s in range(4,14)]
    rows=[]
    def collect(label,idx,ratio,group,mp=None,mo=None,old=None):
        tips=screen(group,ratio,mo=mo,mp=mp)
        for (r,s),run in zip(group,tips):
            near=np.linalg.norm(run[1:],axis=-1).min(axis=-1)
            orig=baseline(r,s,**(old or dict(f_adp=ratio)))
            for mode,a in [('legacy',orig),('new',near)]:
                rows.append(dict(sample=label,id=idx,ratio=ratio,radius=r,seed=s,mode=mode,**contact(a)))
        print(label,idx,len(rows),flush=True)
    collect('match',0,.3,pairs)
    for i,ratio in enumerate([.18,.3,.5]):
        collect('other_seeds',i,ratio,more)
    for i,cap in enumerate((1.28,2.0)):
        collect('cap',i,.3,more,mo=projected_params(Ltot_fac=cap),old=dict(Ltot_fac=cap))
    for i,half in enumerate((.025,.1)):
        # Only the projected rule has a spatial contrast parameter.
        tips=screen(more,.3,mo=projected_params(cue_half=half))
        for (r,s),run in zip(more,tips):
            near=np.linalg.norm(run[1:],axis=-1).min(axis=-1)
            rows.append(dict(sample='cue_half',id=i,ratio=.3,radius=r,seed=s,mode='new',**contact(near)))
    save(folder/'robustness.csv',rows)
    rebased=[rebase(p) for p in DESIGN]
    save(folder/'inputs.csv',[dict(id=i,**p) for i,p in enumerate(rebased)])
    def col(k):
        return np.array([p[k] for p in rebased])
    result=batch(col('sensing_power'),col('sensing_half'),100.,f_adp=col('f_adp'),
                 varied={k:col(k) for k in FIELDS})
    tip=[]
    for i,(old,p) in enumerate(zip(DESIGN,rebased)):
        mp,mo=params(p)
        collect('joint',i,p['f_adp'],pairs,mp,mo,old)
        hit=result['arrival_s'][i]
        tip.append(dict(id=i,arrival_s=hit if np.isfinite(hit) else '',
                        advance_um=result['advance_um'][i],speed=result['mean_um_min'][i]))
    save(folder/'stress_tip.csv',tip)
    save(folder/'robustness.csv',rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['focal','wall'])
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--ids',type=int,nargs='+',choices=range(16),default=list(range(16)))
    parser.add_argument('--dest',type=Path,default=OUT/'runs')
    parser.add_argument('--rerun',action='store_true')
    args=parser.parse_args()
    if args.stage=='focal':
        focal()
    else:
        print(stress_id(),flush=True)
        args.dest.mkdir(parents=True,exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(live,i,args.dest,args.rerun) for i in dict.fromkeys(args.ids)]
            for future in as_completed(futures):
                print('Completed stress',future.result(),flush=True)

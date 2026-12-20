"""Rerun one physical path per dose, seed and candidate. All readouts use the same archive."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import numpy as np
from physical_motor import PANEL, bounded, limits
import recruitment_focal as old

ROOT = Path(__file__).resolve().parents[1]/'results/physical_motion'
OUT = ROOT/'focal'
DOSES = old.DOSES
RADII = old.RADII


def save(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def batch(task):
    group,name,wide = task
    case = PANEL[name]
    seed = 70000+group
    caps = limits(seed,case,8)
    rows,data = [],dict(group=group,name=name,caps=caps)
    radii = RADII if wide else (40,)
    for dose in ((*DOSES,100) if wide else DOSES):
        flags = []
        with bounded(old.sr,seed,case,paired_cells=8,trace=flags):
            paths = old.simulate(group,dose,old.BASE,radii)
        masks = np.array(flags).reshape(360,len(radii),8,6)
        for j,(r,tips) in enumerate(zip(radii,paths,strict=True)):
            old.validate(tips,r)
            speed = np.linalg.norm(np.diff(tips,axis=0),axis=-1)*12.
            assert np.max(speed-caps)<1.e-8 and not np.any(speed[~masks[:,j]]>1.e-8)
            contact,cell = old.contacts(tips)
            rows.append(dict(group=group,name=name,dose=dose,radius=r,vmax=speed.max(),
                             excess=(speed-caps).max(),**contact))
            if r==40:
                data[f't{dose}'],data[f'flags{dose}']=tips,masks[:,j]
    dest = OUT/('wide' if wide else 'screen')
    dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/f'{name}_{group}.npz',**data)
    save(dest/f'{name}_{group}.csv',rows)
    print(group,name,wide,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--names',nargs='+',default=[n for n in PANEL if n not in
                   ('balance','slow','reserve','steady','advance','settle')],choices=PANEL)
    p.add_argument('--groups',nargs='+',type=int,default=list(range(201,205)))
    p.add_argument('--wide',action='store_true')
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(batch,[(g,n,a.wide) for g in a.groups for n in a.names]))

"""Paired one-hour priority controls with equal native path for each matched cell.

From model/, after the priority60 fields and main tracks are present:
    python -B tools/leader_budget.py --verify
    python -B tools/leader_budget.py --run --workers 2
    python -B tools/leader_budget_score.py
Uses the same compiled libraries as priority60.py. Run with assertions on.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from time import perf_counter
from unittest.mock import patch
import argparse
import json
import numpy as np

import priority60 as p
import kinematics_motion as km
import physical_motor as pm
import mech_design as md

OUT = p.BASE.parent / 'leader_budget'
ARMS = ('signal', 'nearest', 'random', 'off')
DOSE = 10000
EPS = 1.e-10
N = len(ARMS)
ALL = p.Clear
select = km.leader


def polar(x):
    return np.hypot(x[...,0], x[...,1]), np.arctan2(x[...,1], x[...,0])


def equalize(old, new):
    """Downscale within each cell. Arms come first, then preparation/radius/cell."""
    d = new - old
    requested = np.hypot(d[...,0],d[...,1]).sum(axis=-1).reshape(N,-1)
    target = requested.min(0)
    target[target < EPS] = 0.
    factor = np.divide(target, requested, out=np.zeros_like(requested), where=requested>0.)
    return old+factor.reshape(-1,1,1)*d, requested.ravel(), target


class Quartet:
    """Keep sensor, switch, and motor code intact. Override one shared rule and the step."""
    def __init__(self, name, groups, radii, match):
        self.match = match
        self.n = len(groups)*len(radii)*8
        self.random = np.concatenate([
            np.tile(np.random.default_rng([972347,g]).integers(6,size=8),len(radii))
            for g in groups])
        self.required = ['rank','switch','noise','reserve']
        if p.setting(name,'on').kind == 'spare':
            self.required.insert(1,'shorten')
        self.seen = []
        self.geometry = ALL(8)
        self.proposed = []
        self.cleared = []
        self.common = []
        self.true_rank = []

    def start(self,soma,ell,phi):
        fixed = self.geometry.start(soma,ell,phi)
        t = soma[:,None,:]+p.f.offset(fixed,phi)-p.f.focal.CENTER
        nearest = (t*t).sum(-1).argmin(-1).reshape(N,self.n)
        assert (nearest==nearest[0]).all()
        self.nearest = nearest[0].copy()
        return fixed

    def route(self,site,s):
        self.seen.append(site)
        if site=='rank':
            self.signal = s.copy()
            mask = select(s)
            self.true_rank.append(np.where(mask.any(1),mask.argmax(1),-1).astype(np.int8))
            a = mask.reshape(N,self.n,6)
            a[1] = self.nearest[:,None]==np.arange(6)
            a[2] = self.random[:,None]==np.arange(6)
            a[3] = False
            self.mask = mask
        elif not np.array_equal(s,self.signal):
            raise ValueError('Leader inputs differ between motor and sensing')
        return self.mask

    def physical(self,s):
        return self.route('reserve' if self.seen[-1]=='noise' else 'noise',s)

    def advance(self,soma,old,soma_new,ell,phi,budget,*,lmax):
        if self.seen!=self.required:
            raise ValueError((self.seen,self.required))
        self.seen.clear()
        if not self.match:
            return self.geometry.advance(soma,old,soma_new,ell,phi,budget,lmax=lmax)
        # First constraint is on the proposed motion, before shaft interactions.
        new, prop, common = equalize(old,p.f.offset(ell,phi))
        le,ph = polar(new)
        s,le,ph = self.geometry.advance(soma,old,soma_new,le,ph,budget,lmax=lmax)
        # Clearance may shorten the move. Common contraction for each cell
        # preserves its separating half-planes and the convex upper length bounds.
        new, safe, final = equalize(old,p.f.offset(le,ph))
        if (safe.reshape(N,-1) > common+1.e-8).any():
            raise ArithmeticError('Clearance enlarged the requested step')
        self.proposed.append(prop)
        self.cleared.append(safe)
        self.common.append(final)
        return s,*polar(new)


def run_controls(name,groups,radii,match=True):
    q = Quartet(name,groups,radii,match)
    with ExitStack() as stack:
        # Patch each imported binding explicitly. p.leader records applied labels.
        for module,repl in [(p,lambda s:q.route('rank',s)),(km,lambda s:q.route('switch',s)),
                            (pm,q.physical),(md,lambda s:q.route('shorten',s))]:
            stack.enter_context(patch.object(module,'leader',repl))
        stack.enter_context(patch.object(p,'Clear',lambda n:q))
        result = p.simulate(name,'on',DOSE,radii,groups=tuple(groups)*N)
    batch = len(groups)*len(radii)
    for key,v in result.items():
        result[key] = v.reshape(N,batch,*v.shape[1:])
    for k,values in [('local',q.true_rank),('proposed',q.proposed),('cleared',q.cleared)]:
        if len(values):
            result[k] = np.asarray(values).reshape(p.STEPS,N,batch,8).transpose(1,2,0,3)
    ranks = result['ranks']
    assert np.array_equal(ranks[0],result['local'][0])
    assert (ranks[1]==q.nearest.reshape(batch,1,8)).all()
    assert (ranks[2]==q.random.reshape(batch,1,8)).all()
    assert (ranks[3]==-1).all()
    enabled = result['enabled']
    assert np.array_equal(enabled,enabled[3:4]|(ranks[...,None]==np.arange(6)))
    if match:
        result['common'] = np.array(q.common).reshape(p.STEPS,batch,8).transpose(1,0,2)
        xy = result['tips']
        steps = np.linalg.norm(np.diff(xy,axis=2),axis=-1)
        violation = max((12*steps-result['caps']).max(),(12*steps[~enabled]).max(initial=0.))
        if violation>1.e-7:
            raise ValueError(('Violates native caps or pauses',violation))
        err = np.max(np.abs(steps.sum(-1)-result['common']))
        if err>1.e-8:
            raise ValueError(('Unequal budget',err))
    return result


def verify():
    """Compare uncontracted signal and null interventions to existing on and off."""
    reports = []
    for name in p.THREE:
        groups = (p.GROUPS[0],)
        radii = (25,60)
        x = run_controls(name,groups,radii,False)
        for mode,index in [('on',0),('off',3)]:
            with np.load(p.BASE/'tracks'/f'{name}_{mode}_{DOSE}.npz') as z:
                ix = [list(z['radii']).index(r) for r in radii]
                assert z['groups'][0]==groups[0]
                for field in ('tips','enabled','adp','gate'):
                    a,b = x[field][index],z[field][ix]
                    np.testing.assert_allclose(a,b,rtol=0,atol=1.e-8)
                    if field=='tips':
                        delta = float(abs(a-b).max())
                np.testing.assert_array_equal(x['local'][index],z['ranks'][ix])
            reports.append(dict(key=name,mode=mode,max_tip_error=delta,group=groups[0],radii=radii))
            print(reports[-1],flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'replay.json').write_text(json.dumps(reports,indent=2),encoding='utf8')


def run(name):
    tic = perf_counter()
    data = run_controls(name,p.GROUPS,p.RADII)
    print('simulated',name,round(perf_counter()-tic,1),flush=True)
    audits = []
    with p.compiled() as check:
        for m,mode in enumerate(ARMS):
            for j,g in enumerate(p.GROUPS):
                for k,r in enumerate(p.RADII):
                    idx = j*len(p.RADII)+k
                    t = data['tips'][m,idx]
                    audit = check(p.f.positions(r)-p.f.focal.CENTER,t)
                    if any(n for label,n in audit.items() if label.endswith(('_frames','_intervals'))):
                        raise ValueError((name,mode,g,r,audit))
                    contacted = np.linalg.norm(t[:-1],axis=-1).min(-1)<=2.
                    before = ~np.logical_or.accumulate(contacted,axis=0)
                    ligand = data['adp'][m,idx][before]
                    if not len(ligand) or not np.isfinite(ligand).all() or ligand.min()<=0:
                        raise ValueError(('Prearrival ADP',name,mode,g,r))
                    audits.append(dict(key=name,mode=mode,group=g,radius=r,
                                       min_adp=float(ligand.min()),**audit))
    # All declining profiles have identical leader and follower limits over time.
    caps = data.pop('caps')
    assert (caps==caps[0:1,:,:1]).all()
    data['vmax'] = caps[0,:,0]
    dest = OUT / (name+'.npz')
    tmp = dest.with_suffix('.partial.npz')
    np.savez_compressed(tmp,**data,key=name,arms=ARMS,groups=p.GROUPS,radii=p.RADII,
        dose=DOSE,settings=json.dumps(asdict(p.setting(name,'on'))),verification=json.dumps(audits))
    tmp.replace(dest)
    print('checked and saved',name,len(audits),dest.stat().st_size,round(perf_counter()-tic,1),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    parser.add_argument('--keys',nargs='+',choices=p.THREE,default=p.THREE)
    args = parser.parse_args()
    if args.verify:
        verify()
    if args.run:
        if not (OUT/'replay.json').is_file():
            raise RuntimeError('First run --verify using priority60 main tracks')
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run,args.keys))


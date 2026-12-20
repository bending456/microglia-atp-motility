"""Pairwise challenge at 60 µm, 10 mM. No noise privilege. Release at first arrival.

Independent of the four-arm result files. Require the priority60 field kernel,
1 h fields and initial conditions as for leader_budget.py. Run from model/.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
import argparse,json
import numpy as np
from leader_budget import OUT,EPS,DOSE,ARMS,polar,ALL,select,p,km,md,pm,Quartet

NORMAL = p.setting
N = 8*len(p.GROUPS)
CHOICES = ARMS[1:]


def no_noise_privilege(name,mode):
    s = NORMAL(name,mode)
    assert s.motor.motor.noise0==s.motor.motor.noise1==1.
    return replace(s,motor=replace(s.motor,jitter=1.))


class Comparison(Quartet):
    def __init__(self,key,mode):
        self.mode = mode
        self.released = np.zeros(N,dtype=bool)
        self.paired = []
        self.required = ['rank','switch','noise','reserve']
        if NORMAL(key,'on').kind=='spare':
            self.required.insert(1,'shorten')
        self.seen = []
        self.geometry = ALL(8)

    def start(self,soma,ell,phi):
        fixed = self.geometry.start(soma,ell,phi)
        t = soma[:,None,:]+p.f.offset(fixed,phi)-p.f.focal.CENTER
        assert np.array_equal(t[:N],t[N:])
        if self.mode=='nearest':
            self.label = (t[:N]**2).sum(-1).argmin(-1)
        elif self.mode=='random':
            self.label = np.concatenate([np.random.default_rng([972347,g]).integers(6,size=8)
                                         for g in p.GROUPS])
        else:
            assert self.mode=='off'
            self.label = np.full(N,-1)
        return fixed

    def route(self,site,s):
        self.seen.append(site)
        if site=='rank':
            self.signal = s.copy()
            self.mask = select(s)
            self.mask[N:] = self.label[:,None]==np.arange(6)
        elif not np.array_equal(s,self.signal):
            raise ValueError('Nonidentical signal')
        return self.mask

    def contract(self,old,ell,phi):
        d = p.f.offset(ell,phi)-old
        requested = np.linalg.norm(d,axis=-1).sum(-1).reshape(2,N)
        low = requested.min(0)
        low[low<EPS] = 0.
        factor = np.divide(low,requested,out=np.zeros_like(requested),where=requested>0.)
        le,ph = polar(old+factor.reshape(-1,1,1)*d)
        keep = np.tile(self.released,2)[:,None]
        return np.where(keep,ell,le),np.where(keep,phi,ph)

    def advance(self,soma,old,soma_new,ell,phi,budget,*,lmax):
        assert self.seen==self.required
        self.seen.clear()
        gap = np.linalg.norm(soma[:,None,:]+old-p.f.focal.CENTER,axis=-1).min(-1)
        self.released |= (gap.reshape(2,N)<=2.).any(0)
        self.paired.append(~self.released)
        le,ph = self.contract(old,ell,phi)
        s,le,ph = self.geometry.advance(soma,old,soma_new,le,ph,budget,lmax=lmax)
        return s,*self.contract(old,le,ph)


def run(key):
    with p.compiled() as audit:
        for mode in CHOICES:
            q = Comparison(key,mode)
            with ExitStack() as stack:
                for module,repl in [(p,lambda s:q.route('rank',s)),(km,lambda s:q.route('switch',s)),
                                    (pm,q.physical),(md,lambda s:q.route('shorten',s))]:
                    stack.enter_context(patch.object(module,'leader',repl))
                stack.enter_context(patch.object(p,'Clear',lambda n:q))
                stack.enter_context(patch.object(p,'setting',no_noise_privilege))
                x = p.simulate(key,'on',DOSE,(60,),groups=p.GROUPS*2)
            for k,v in x.items():
                x[k]=v.reshape(2,len(p.GROUPS),*v.shape[1:])
            paired = np.asarray(q.paired).reshape(720,8,8).transpose(1,0,2)
            t = x['tips']
            gaps = np.linalg.norm(t,axis=-1).min(-1)
            assert np.array_equal(paired,~np.logical_or.accumulate((gaps[:,:,:-1]<=2.).any(0),axis=1))
            d = np.linalg.norm(np.diff(t,axis=2),axis=-1)
            assert np.max(np.ptp(d.sum(-1),axis=0)[paired])<1.e-8
            assert (12*d-x['caps']).max()<1.e-7 and (12*d[~x['enabled']]).max(initial=0.)<1.e-7
            assert (x['ranks'][1]==q.label.reshape(8,1,8)).all()
            assert (x['enabled']|(x['ranks'][...,None]!=np.arange(6))).all()
            assert x['adp'][~np.logical_or.accumulate(gaps[:,:,:-1]<=2,axis=2)].min()>0.
            checks=[]
            for track in t.reshape(-1,721,8,6,2):
                a = audit(p.f.positions(60)-p.f.focal.CENTER,track)
                assert not any(n for k,n in a.items() if k.endswith(('_frames','_intervals')))
                checks.append(a)
            x['caps']=x['caps'][0,:,0]
            dest = OUT/f'sensitivity_{key}_{mode}.npz'
            tmp = dest.with_suffix('.partial.npz')
            np.savez_compressed(tmp,**x,key=key,mode=mode,groups=p.GROUPS,radius=60,dose=DOSE,
                    paired=paired,verification=json.dumps(checks),jitter=1.)
            tmp.replace(dest)
            print('completed',key,mode,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=(1,2),default=1)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run,p.THREE))


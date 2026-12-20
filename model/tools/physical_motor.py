"""Bounded tip capacity, persistent heterogeneity and local gradient steering."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import sys
from unittest.mock import patch

import numpy as np
from directed_limits_motion import constrain, DIRECT, REST, Setting
from kinematics_motion import moving, Motor, leader


@dataclass(frozen=True)
class Profile(Setting):
    center: float = 6.
    spread: float = .55
    turn: float = 0.
    basal: float = 1.

    def __post_init__(self):
        super().__post_init__()
        if not (2 < self.center < self.cap and 0 <= self.spread <= 2 and
                0 <= self.turn <= 1 and 0 < self.basal <= 1):
            raise ValueError("invalid capacity or steering")


def limits(seed,case,n):
    """Random capacities stay fixed across time, ATP challenges and paired arms."""
    if not isinstance(case, Profile):
        return np.full((n,6),case.cap)
    rng = np.random.default_rng([718339,seed])
    z = .3*rng.normal()+.5*rng.normal(size=(n,1))+np.sqrt(.66)*rng.normal(size=(n,6))
    offset = np.log((case.center-2)/(case.cap-case.center))
    return 2.+(case.cap-2.)/(1.+np.exp(-offset-case.spread*z))


@dataclass(frozen=True)
class Reserve(Profile):
    """Protect growth space for one locally selected process within the same total budget."""
    follower: float = 1.

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.follower <= self.basal:
            raise ValueError("invalid basal share")


@dataclass(frozen=True)
class Focus(Reserve):
    """Scale fluctuations in the uniquely highest smoothed agonist direction."""
    jitter: float = .35

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.jitter <= 1.:
            raise ValueError("invalid priority jitter")


def reserve_growth(ell,length,focus,l0,lmax,mo):
    """Nonleaders never have to give back existing length or make room by jumping."""
    gain = np.maximum(0.,length-ell)*(~focus)
    stable = np.minimum(length,ell)*(~focus)
    left = ell.shape[1]*l0*mo.Ltot_fac - lmax - stable.sum(1,keepdims=True)
    fraction = np.clip(left/np.maximum(1.e-12,gain.sum(1,keepdims=True)),0.,1.)
    return np.where(focus.any(1,keepdims=True),length-(1.-fraction)*gain,length)


def steering(ell,phi,sa,sr,smp,l0,mo,mp,dt):
    """Missing fraction of transverse steering on the rear half of a cell."""
    gx,gy = smp['gx'][:,1:],smp['gy'][:,1:]
    g = np.hypot(gx,gy)
    ag = smp['B']+mp.atp_rel*smp['A']
    scale = mo.cue_half*(mp.koff/mp.kon*1e6+ag[:,:1]+ag[:,1:])
    bias = (l0*g)**2/((l0*g)**2+scale**2)
    c,s = np.cos(phi),np.sin(phi)
    parallel = (gx*c+gy*s)/np.maximum(g,1.e-12)
    transverse = (gy*c-gx*s)/np.maximum(g,1.e-12)
    return ((dt/60.)*np.minimum(mo.kappa_phi,mo.v_ext_max/ell)*sa*(1.-sr)*bias*
            transverse*(1.-np.minimum(1.,1.+parallel)**2))


@contextmanager
def bounded(module,seed,case,*,paired_cells=None,trace=None,diagnostics=None):
    original = module.projected_step
    allocate = sys.modules[original.__module__].allocate_length
    caps = signal = None
    def steer(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi):
        nonlocal signal
        if isinstance(case,Reserve):
            ligand = smp['B']+mp.atp_rel*smp['A']
            signal = ligand.copy() if signal is None else signal+(-np.expm1(-dt/30.))*(ligand-signal)
        if isinstance(case,Focus):
            sd = sd*np.where(leader(signal),case.jitter,1.)
        length,theta = original(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi)
        if case.turn:
            theta += case.turn*steering(ell,phi,sa,sr,smp,l0,mo,mp,dt)
        return length,theta
    steer.__module__ = original.__module__
    with patch.object(module,"projected_step",steer), moving(
            module,seed,case.motor,paired_cells=paired_cells,trace=trace):
        candidate = module.projected_step
        def step(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi):
            nonlocal caps
            if caps is None:
                n = paired_cells or len(ell)
                caps = np.tile(limits(seed,case,n),(len(ell)//n,1))
            a = smp["A"][:,:1]
            q = a*a/(a*a+case.motor.half**2)
            gain = 1.+case.gain*q
            mo = replace(mo,v_ext_max=mo.v_ext_max*gain,v_ret_max=mo.v_ret_max*gain)
            target,angle = candidate(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi)
            step_cap = caps*(case.basal+(1.-case.basal)*q)*dt/60.
            if isinstance(case,Reserve):
                focus = leader(signal)
                b = np.where(focus,case.basal,case.follower)
                step_cap = caps*(b+(1.-b)*q)*dt/60.
            length,theta = constrain(ell,phi,target,angle,step_cap,l0,lmax,mo,allocate,case.soft)
            if isinstance(case,Reserve):
                length = reserve_growth(ell,length,focus,l0,lmax,mo)
            if diagnostics is not None:
                def rate(x,y):
                    return np.hypot(x-ell,2.*np.sqrt(ell*x)*np.sin(.5*(y-phi)))*60./dt
                diagnostics.append((rate(target,angle),rate(length,theta)))
            return length,theta
        with patch.object(module,"projected_step",step):
            yield


def profile(lo=.40,hi=.95,k=45.,gain=1.7,center=6.,turn=0.,basal=1.,
            priority=True,noise=.35,spread=.55,capacity=1.):
    return Profile(Motor(lo,hi,noise,noise,priority=priority,half=k,capacity=capacity),
                   gain=gain,cap=10.,center=center,spread=spread,turn=turn,basal=basal)


PANEL = {
    "variable":profile(),
    "pause":profile(.37,.02,35.,0.,noise=1.),
    "turn":profile(turn=1.),
    "turn7":profile(turn=1.,center=7.),
    "partial":profile(turn=.5,center=6.5),
    "gate":profile(.5,1.,35.,turn=1.,basal=.50,center=6.5),
    "fast":profile(.6,1.,35.,turn=1.,basal=.40,center=7.,gain=2.6),
    "equal":profile(.6,1.,35.,turn=1.,basal=.50,center=6.5,priority=False),
    "uniform":profile(.90,1.,35.,turn=1.,basal=.35,center=6.5,priority=False),
    "floor":profile(.9,1.,35.,turn=1.,basal=.38,center=7.,gain=2.6,spread=.35),
    "pause2":profile(.38,.02,35.,0.,noise=1.,basal=.7),
    "pause3":profile(.45,.05,35.,0.,noise=1.,basal=.65,priority=False),
    "balance":profile(.74,1.,45.,turn=.65,basal=.32,center=6.55,spread=.32),
    "slow":profile(.55,.21,28.,0.,noise=1.,turn=.6,capacity=.70),
    "reserve":Reserve(Motor(.9,1.,.35,.35,half=43.),cap=10.,center=6.25,
                      spread=.36,turn=1.,basal=.38,follower=.24),
    "steady":Reserve(Motor(.57,.24,1.,1.,half=28.,capacity=.66),
                     gain=0.,cap=10.,turn=1.),
    "advance":Focus(Motor(.9,1.,.35,.35,half=46.),cap=10.,center=6.75,
                    spread=.36,turn=1.,basal=.36,follower=.225),
    "settle":Focus(Motor(.57,.24,1.,1.,half=28.,capacity=.70),
                   gain=0.,cap=10.,turn=1.),
    "pause10":profile(.52,.30,28.,0.,noise=1.,priority=False,turn=.5),
    "pause11":profile(.50,.30,24.,0.,noise=1.,priority=False,turn=1.),
    "pause12":profile(.53,.32,22.,0.,noise=1.,priority=False,turn=.25),
    "pause13":profile(.57,.31,26.,0.,noise=.8,priority=False,turn=.5),
    "pause14":profile(.56,.22,30.,0.,noise=1.,turn=1.,capacity=.6),
    "rise7":profile(.90,1.,42.,turn=1.,basal=.27,center=6.45,spread=.37),
    "rise8":profile(.84,1.,43.,turn=1.,basal=.30,center=6.55,spread=.40),
    "rise9":profile(.93,1.,44.,turn=1.,basal=.27,center=6.5,spread=.35),
    "rise1":profile(.88,1.,42.,turn=1.,basal=.26,center=6.25,priority=False,spread=.40),
    "rise2":profile(.90,1.,43.,turn=1.,basal=.26,center=6.25,spread=.40),
    "rise3":profile(.85,1.,45.,turn=1.,basal=.29,center=6.4,spread=.48),
    "rise4":profile(.75,1.,43.,turn=1.,basal=.32,center=6.4,priority=False,spread=.40),
    "rise5":profile(.62,1.,40.,turn=1.,basal=.42,center=6.4,priority=False,spread=.45),
    "rise6":profile(.9,1.,42.,turn=.85,basal=.27,center=6.35,spread=.40),
    "pause4":profile(.55,.20,35.,0.,noise=1.,priority=False),
    "pause5":profile(.55,.22,35.,0.,noise=1.,priority=False,turn=.5),
    "pause6":profile(.65,.30,35.,0.,noise=1.,priority=False,capacity=.7),
    "pause7":profile(.49,.19,35.,0.,noise=1.,priority=False,turn=1.),
    "pause8":profile(.4,.08,35.,0.,noise=1.,capacity=.72),
    "pause9":profile(.4,.12,35.,0.,noise=1.,capacity=.6,turn=.5),
}

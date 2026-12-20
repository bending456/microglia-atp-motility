"""Experimental pause and surveillance models for projected processes."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
from unittest.mock import patch
import sys
import numpy as np


@dataclass(frozen=True)
class Motor:
    low: float = .5
    high: float = .5
    noise0: float = 1.
    noise1: float = 1.
    priority: bool = True
    requested: bool = False
    memory: str = "ou1"
    tau: float = 30.
    half: float = 60.
    capacity: float = 1.

    def __post_init__(self):
        x = (self.low,self.high,self.noise0,self.noise1,self.tau,self.half,self.capacity)
        if (not np.isfinite(x).all() or not 0 <= self.low <= 1 or not 0 <= self.high <= 1
            or min(self.noise0,self.noise1)<0 or min(self.tau,self.half,self.capacity)<=0):
            raise ValueError("Invalid motor parameters")


def response(a,case):
    q = a**2/(a**2+case.half**2)
    return case.low+(case.high-case.low)*q, case.noise0+(case.noise1-case.noise0)*q


def leader(signal):
    """Select only a unique tip with more agonist than the soma."""
    x = signal[:,1:]
    best = (x==x.max(axis=1,keepdims=True)) & (x>signal[:,:1])
    return best & (best.sum(axis=1,keepdims=True)==1)


@contextmanager
def moving(module,seed,case,*,paired_cells=None,trace=None):
    """Install outside correlated(). Pausing suppresses motion before length allocation."""
    original = module.projected_step
    mechanics = sys.modules[original.__module__]
    allocate = mechanics.allocate_length
    active = signal = enabled = None
    rng = np.random.default_rng([984723,seed])

    def budget(ell,dl,l0,lmax,mo):
        return allocate(ell,dl if np.ndim(dl)==0 else dl*enabled,l0,lmax,mo)

    def step(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi):
        nonlocal active,signal,enabled
        n = paired_cells or len(ell)
        if len(ell)%n:
            raise ValueError("Inconsistent group size")
        p,amp = response(smp["A"][:,:1],case)
        if case.requested:
            u = sa*(1.-sr)+sr
            p = .25+.75*u*u/(.36+u*u)
        jump = -np.expm1(-dt/case.tau)
        prob = p if active is None else (1.-jump)*active+jump*p
        active = np.tile(rng.random(ell[:n].shape),(len(ell)//n,1)) < prob
        enabled = active
        if case.priority:
            ligand = smp["B"] + mp.atp_rel*smp["A"]
            signal = ligand.copy() if signal is None else signal+(-np.expm1(-dt/30.))*(ligand-signal)
            focus = leader(signal)
            enabled = active | focus
            amp = np.where(focus,1.,amp)
        if trace is not None:
            trace.append(enabled.copy())
        if case.capacity!=1.:
            mo = replace(mo,v_ext_max=mo.v_ext_max*case.capacity,v_ret_max=mo.v_ret_max*case.capacity)
        length,angle = original(ell,phi,sa,sr,smp,l0,sd*amp,lmax,mo,mp,dt,noise_l,noise_phi)
        return length,np.where(enabled,angle,phi)

    with patch.object(mechanics,"allocate_length",budget), patch.object(module,"projected_step",step):
        yield

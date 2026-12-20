"""Reversible motor recruitment for projected processes, without access to the source."""
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch
import numpy as np


def duty(sa, sr, half=.6):
    """Total requested fraction = extension plus withdrawal, with withdrawal priority."""
    if not np.isfinite(half) or half <= 0:
        raise ValueError("invalid half-activation")
    u = sa*(1.-sr) + sr
    return .25 + .75*u*u/(half*half+u*u)


def transition(p, dt, tau):
    """Conditional probabilities of being active given paused or active at start."""
    if not np.isfinite([dt, tau]).all() or dt < 0 or tau <= 0:
        raise ValueError("invalid duration")
    q = -np.expm1(-dt/tau)
    return p*q, 1.-(1.-p)*q


@contextmanager
def recruited(module, seed, mode="switch", *, paired_cells=None, half=.6,
              tau=30., capacity=1.):
    """Gate signal-driven motion. Surveillance and passive recoil remain when paused."""
    if mode not in ("continuous", "mean", "switch") or not np.isfinite(capacity) or capacity <= 0:
        raise ValueError("invalid motor setting")
    original = module.projected_step
    rng = np.random.default_rng([984723,seed])
    active = None

    def step(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi):
        nonlocal active
        if capacity != 1.:
            mo = replace(mo, v_ext_max=capacity*mo.v_ext_max,
                         v_ret_max=capacity*mo.v_ret_max)
        if mode != "continuous":
            p = duty(sa,sr,half)
            if mode == "switch":
                n = paired_cells or len(ell)
                if len(ell)%n:
                    raise ValueError("inconsistent group size")
                on,stay = transition(p,dt,tau)
                chance = p if active is None else np.where(active,stay,on)
                draw = np.tile(rng.random(ell[:n].shape),(len(ell)//n,1))
                active = draw < chance
                sa, sr = sa*active, sr*active
            else:
                # Match both motor fractions independently, including competition.
                protrude = p*sa*(1.-sr)
                sr = p*sr
                sa = protrude/(1.-sr)
        return original(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi)

    with patch.object(module,"projected_step",step):
        yield

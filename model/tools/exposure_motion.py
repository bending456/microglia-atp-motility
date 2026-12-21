"""Finite velocity memory for shaft and angular innovations, in a scoped run."""
from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch
import numpy as np

# (velocity correlation time in s, scale on original long-time noise amplitude)
MOTION = {"white": (0.,1.), "white_low": (0.,1./3.),
          "ou1": (30.,1.), "ou_low": (30.,1./3.),
          "short": (10.,1.), "long": (90.,1.)}


@lru_cache(None)
def coefficients(dt,tau):
    """Joint Gaussian update of velocity and its time integral.

    Velocity is standardized to unit stationary variance. Time is in units
    of tau. The integral is normalized to match long-time white diffusion.
    """
    if not np.isfinite([dt,tau]).all() or min(dt,tau)<=0.:
        raise ValueError("positive finite time scales required")
    h = dt/tau
    b = -np.expm1(-h)
    q = -np.expm1(-2.*h)
    # Var(integral | initial velocity) = 2h - 2b - b^2.
    v = (2.*h-2.*b-b*b if h>1.e-3 else
         h**3*(2./3.-h/2.+7.*h**2/30.-h**3/12.))
    s = np.sqrt(q)
    c = b*b/s
    return 1.-b,s,b,c,np.sqrt(v-c*c),np.sqrt(2.*h)


def advance(state,z,extra,dt,tau):
    a,s,b,c,r,n = coefficients(dt,tau)
    return a*state+s*z,(b*state+c*z+r*extra)/n


@contextmanager
def correlated(module,seed,settings,*,paired_cells=None):
    """Install a fresh process, preserving all other random streams.

    With paired_cells=8, all radial layouts of the same preparation share
    motion noise. No velocity persists between independent calls.
    """
    tau,scale = MOTION[settings]
    original = module.projected_step
    rng = np.random.default_rng([492071,seed])
    state = None

    def step(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi):
        nonlocal state
        if tau:
            z = np.stack([noise_l,noise_phi])
            n = paired_cells or len(ell)
            if len(ell)%n:
                raise ValueError("inconsistent group size")
            if state is None:
                state = rng.standard_normal(z[:,:n].shape)
            state,out = advance(state,z[:,:n],rng.standard_normal(state.shape),dt,tau)
            noise_l,noise_phi = np.tile(out,(1,len(ell)//n,1))
        return original(ell,phi,sa,sr,smp,l0,sd*scale,lmax,mo,mp,dt,noise_l,noise_phi)

    with patch.object(module,"projected_step",step):
        yield

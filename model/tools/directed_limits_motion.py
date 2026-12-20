"""Scoped bounds on the 2-D motor step, in the frame of the current soma."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import sys
from unittest.mock import patch

import numpy as np
from kinematics_motion import Motor, moving


@dataclass(frozen=True)
class Setting:
    motor: Motor
    gain: float = 1.7
    cap: float = 6.
    soft: bool = False

    def __post_init__(self):
        if not np.isfinite([self.cap,self.gain]).all() or self.cap <= 0 or self.gain < 0:
            raise ValueError("Invalid speed limit or gain")


DIRECT = Setting(Motor(.4,.95,.35,.35,half=45.))
REST = Setting(Motor(.37,.02,1.,1.,half=35.),gain=0.)
PRIMARY = {"direct6":DIRECT,"rest6":REST}


def constrain(ell,phi,target,angle,step,l0,lmax,mo,allocate,soft=False):
    """Scale axial and angular increments together, then enforce the exact chord bound."""
    dl = target-ell
    da = np.arctan2(np.sin(angle-phi),np.cos(angle-phi))
    chord = np.hypot(dl,2.*np.sqrt(ell*target)*np.sin(.5*da))
    ratio = chord/step
    if soft:
        scale = np.divide(np.tanh(ratio),ratio,out=np.ones_like(ratio),where=ratio>0.)
    else:
        scale = 1./np.maximum(1.,ratio)
    length = allocate(ell,dl*scale,l0,lmax,mo)
    spare = np.maximum(0.,step**2-(length-ell)**2)
    maximum = 2.*np.arcsin(np.minimum(1.,np.sqrt(spare/(4.*ell*length))))
    return length,phi+np.clip(da*scale,-maximum,maximum)


@contextmanager
def bounded(module,seed,case,*,paired_cells=None,trace=None,diagnostics=None):
    """Install outside correlated(). The tissue solver subsequently updates soma and geometry."""
    allocate = sys.modules[module.projected_step.__module__].allocate_length
    with moving(module,seed,case.motor,paired_cells=paired_cells,trace=trace):
        original = module.projected_step

        def step(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi):
            if case.gain:
                a = smp["A"][:,:1]
                gain = 1.+case.gain*a*a/(case.motor.half**2+a*a)
                mo = replace(mo,v_ext_max=mo.v_ext_max*gain,v_ret_max=mo.v_ret_max*gain)
            target,angle = original(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi)
            length,theta = constrain(ell,phi,target,angle,case.cap*dt/60.,l0,lmax,mo,allocate,case.soft)
            if diagnostics is not None:
                def rate(x,y):
                    return np.hypot(x-ell,2.*np.sqrt(ell*x)*np.sin(.5*(y-phi)))*60./dt
                diagnostics.append((rate(target,angle),rate(length,theta)))
            return length,theta

        with patch.object(module,"projected_step",step):
            yield

"""Frozen mechanistic perturbations. All doses use the same equations and parameters."""
from contextlib import contextmanager
from dataclasses import dataclass, replace, asdict
from pathlib import Path
from unittest.mock import patch
import numpy as np
import physical_motor as pm
from clear_choice import TUNED
from kinematics_motion import leader

OUT=Path(__file__).resolve().parents[1]/'results/mechanism'
FIT=tuple(range(241,245))
TEST=tuple(range(245,253))
DOSES=(1000,3000,10000)
FALL=pm.PANEL['settle']
BASE=replace(FALL,motor=replace(FALL.motor, high=.57))


@dataclass(frozen=True)
class Spec:
    family:str
    motor:pm.Focus
    kind:str='none'
    strength:float=0.


def catalog():
    out={}
    for i,p in enumerate((.47,.57,.67)):
        base=replace(BASE,motor=replace(BASE.motor,low=p,high=p))
        out[f'constant{i}']=Spec('constant',base)
        for j,k in enumerate((.38,1.-.24/.57,.78)):
            # Match the *fractional* decrement of activation or continuous step size.
            c=replace(base,motor=replace(base.motor,high=(.24 if i==1 and j==1 else p*(1.-k))))
            out[f'pause{i}{j}']=Spec('pause',c)
            out[f'slow{i}{j}']=Spec('slow',base,'slow',k)
            out[f'spare{i}{j}']=Spec('spare',base,'spare',k)
            out[f'desens{i}{j}']=Spec('desens',base,'desens',(2.,4.,10.)[j])
            out[f'sensing{i}{j}']=Spec('sensing',base,'sensing',(.5,.8,1.)[j])
    assert out['pause11'].motor==FALL
    for i,center in enumerate((7.2,7.9,8.6)):
        for j,half in enumerate((40.,50.,60.)):
            c=replace(TUNED,center=center,motor=replace(TUNED.motor,half=half))
            out[f'rise{i}{j}']=Spec('rise',c)
            # Intrinsic motor response only, no dose-dependent activation.
            out[f'drive{i}{j}']=Spec('drive',replace(c,motor=replace(c.motor,high=c.motor.low)))
            # Dose-dependent recruitment only, no direct speed or capacity gain.
            m=replace(TUNED.motor,low=(.03,.16,.30)[i],high=1.,half=half)
            out[f'recruit{i}{j}']=Spec('recruit',replace(TUNED,motor=m,gain=0.,basal=1.,follower=1.))
    assert out['rise11'].motor==TUNED
    return out


CANDIDATES=catalog()
RISE=('rise','drive','recruit','constant')
DECLINE=('pause','slow','spare','desens','sensing','constant')


@contextmanager
def motion(module,seed,case,*,spec,paired_cells=None,trace=None,**kwargs):
    """Reduce proposed chords continuously before collision handling and chemical feedback."""
    with pm.bounded(module,seed,case,paired_cells=paired_cells,trace=trace,**kwargs):
        if spec.kind not in ('slow','spare'):
            yield
            return
        original=module.projected_step
        signal=None
        def reduce(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi):
            nonlocal signal
            a=smp['A'][:,:1]
            q=a*a/(a*a+case.motor.half**2)
            fraction=1.-spec.strength*q
            if spec.kind=='spare':
                lig=smp['B']+mp.atp_rel*smp['A']
                signal=lig.copy() if signal is None else signal+(-np.expm1(-dt/30.))*(lig-signal)
                fraction=np.where(leader(signal),1.,fraction)
            le,ph=original(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,dt,noise_l,noise_phi)
            x=ell*np.cos(phi)
            y=ell*np.sin(phi)
            x+=fraction*(le*np.cos(ph)-x)
            y+=fraction*(le*np.sin(ph)-y)
            return np.hypot(x,y),np.arctan2(y,x)
        with patch.object(module,'projected_step',reduce):
            yield


@contextmanager
def signal_change(spec):
    if spec.kind in ('desens','sensing'):
        from mech_signal import intervention
        with intervention(spec.kind,spec.strength):
            yield
    else:
        yield

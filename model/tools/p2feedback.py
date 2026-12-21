"""Local purinergic modulation of stochastic arm activity, with no ranking."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import membrane_compare_run as base
import numpy as np

OUT = Path(__file__).resolve().parents[1]/"results"/"p2feedback"
FIRST = tuple(range(245,253))
FRESH = tuple(range(601,617))
PARAMS = {"local":(.02,2), "equal":(.02,2), "pooled":(.02,2),
          "weak":(.04,2), "strong":(.01,4), "pip_only":(.25,2),
          "membrane_off":(.02,2)}
COLAB_CASES = {
    "primary": ("original_on","membrane_off","local","pip_only","pooled","strong","weak","equal"),
    "replication": ("original_on","membrane_off","local","strong","pip_only"),
    "speed": ("original_on","membrane_off","local","strong")}


def activity(case, p0, occ, pip):
    """Compute activity targets BEFORE the existing 30 s motor persistence filter.

    Arrays have one row per cell. Column 0 is the soma, 1..6 are the tips.
    The local transfer receives no motion, position, distance or arm identity.
    """
    half, n = PARAMS[case]
    if occ.shape != pip.shape or occ.ndim!=2 or occ.shape[1]!=7 or p0.shape!=occ[:,:1].shape:
        raise ValueError("Expected (cells,7) signaling arrays and a (cells,1) basal target")
    if case=="pip_only":
        drive = pip[:,1:]
    else:
        excess = np.maximum(occ[:,1:]-occ[:,:1],0.)
        drive = excess*(pip[:,1:]/(pip[:,1:]+.1))
    u = drive**n
    rescue = u/(u+half**n)
    if case=="membrane_off":
        rescue.fill(0.)
    if case=="pooled":
        rescue[:] = rescue.mean(axis=1,keepdims=True)
    target = p0 + (1.-p0)*rescue
    if not np.isfinite(target).all() or target.min()<0 or target.max()>1:
        raise ArithmeticError("Invalid movement target")
    return target,drive


class Local:
    """Advance chemistry first, then pass the same interval's signal to the switch."""
    def __init__(self, case):
        self.case=case
        self.standard=base.km.response
        self.calls=0
        self.samples=[]

    def build(self, *args):
        self.cell=base.er.MovingMembrane(*args, cfg=base.er.BASE)
        if self.cell.mo.K_a != .1:
            raise ValueError("Unexpected PIP3 gate")
        return self

    def __call__(self, ell, smp, sample):
        if self.calls!=len(self.samples):
            raise RuntimeError("Motor skipped the preceding interval")
        signals=self.cell(ell,smp,sample)
        pop=self.cell.pop[:,::self.cell.cfg.bins,:2]
        # The fraction among responsive R and RA is used in the existing
        # PI3K competition. Desensitized states remain in the inventory.
        responsive=pop.sum(-1)
        if responsive.min()<=0.:
            raise ArithmeticError("Empty responsive population")
        self.occ=pop[...,1]/responsive
        self.pip=self.cell.y[:,37:81:7].copy()
        self.calls+=1
        return signals

    def response(self, soma_atp, cfg):
        if self.calls!=len(self.samples)+1 or cfg.priority or cfg.requested:
            raise RuntimeError("Invalid timing or motor override")
        p0,amplitude=self.standard(soma_atp,cfg)
        target,drive=activity(self.case,p0,self.occ,self.pip)
        self.samples.append((self.occ,self.pip,drive,target))
        return target,amplitude


def simulate(case, dose, radius, groups, mode="focal", *, steps=None, ideal=False,
             expected=False):
    """Run an uninterrupted batch. Use separate processes for concurrent jobs."""
    if steps is None:
        steps=720 if mode=="focal" else 120
    if case=="original_on":
        if steps!=720 or mode!="focal" or ideal or expected:
            raise ValueError("Original comparator is an unmodified focal reference")
        return base.simulate((case,dose,radius,tuple(groups)))
    if case not in PARAMS:
        raise ValueError(case)
    model=Local(case)
    with ExitStack() as ctx:
        for mod in (base.p,base.p.pm,base.km,base.md):
            ctx.enter_context(patch.object(mod,"leader",side_effect=AssertionError("arm ranking")))
        ctx.enter_context(patch.object(base.p.pm,"reserve_growth",
                                       side_effect=AssertionError("growth priority")))
        ctx.enter_context(patch.object(base.km,"response",model.response))
        result=base.motor.simulate(model.build,dose,groups=tuple(groups),radius=radius,
            steps=steps,mode=mode,equal_caps=case=="equal",ideal=ideal,expected=expected)
    if len(model.samples)!=steps or model.calls!=steps:
        raise ValueError("Motor and membrane clocks disagree")
    out={k:result[k] for k in ("soma","tips","expr","caps","enabled")}
    out.update(dict(zip(("occ","pip","drive","target"),map(np.stack,zip(*model.samples)))))
    out["mass_error"]=np.array(model.cell.mass_error)
    return out


def design():
    for case in COLAB_CASES["primary"]:
        yield case,10000,60,FIRST,"focal"
    for case in COLAB_CASES["replication"]:
        yield case,10000,60,FRESH,"focal"
    for dose in (1000,3000,10000):
        for case in COLAB_CASES["speed"]:
            yield case,dose,40,FIRST,"focal"
    for dose,radius in ((10000,25),(10000,50),(10000,55),(100,60),(1000,60),(3000,60)):
        for case in ("original_on","membrane_off","local","strong"):
            yield case,dose,radius,FIRST,"focal"
    for case in ("membrane_off","local","pip_only","strong"):
        for mode,dose in (("uniform",10000),("zero",0)):
            yield case,dose,60,FIRST,mode


def label(job):
    case,dose,radius,groups,mode=job
    return f"{case}_{dose}_{radius}_{groups[0]}_{mode}"

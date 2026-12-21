"""Local persistence and cross-arm inhibition upstream of motor transport.

Each primary has an identical zero-initialized history of receptor activity
coincident with bound actin. The equations take neither coordinates nor ranks.
"""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import transport as t
from transport import FIRST,FRESH,PAIRED,ac,label,DT

OUT=t.OUT.parent/"stability"
BASELINES=("original_on","coupled")
COLAB_CASES={"primary":("original_on","coupled","local","inhibition","both"),
             "replication":("original_on","coupled","both"),
             "paired":("coupled","both"),"control":("silent",)}
# L controls local stabilization and resistance to inhibition, G the
# strength of cross-arm inhibition, tau the signal memory in seconds.
CASES={"local":(12.,0.,90.),"inhibition":(0.,12.,90.),"both":(12.,12.,90.),
       "silent":(12.,12.,90.),"disabled":(0.,0.,90.),
       "weak":(6.,6.,90.),"strong":(24.,24.,90.),
       "short":(12.,12.,30.),"long":(12.,12.,300.),
       "global":(12.,12.,90.),"no_shield":(12.,12.,90.)}


def design():
    for stage,cases in COLAB_CASES.items():
        for case in cases:
            yield stage,case,0 if stage=="control" else 10000,60,FRESH if stage=="replication" else FIRST
    for case in ("coupled","both"):
        yield "freshpairs",case,10000,60,FRESH
    for case in ("local","inhibition","global","no_shield","weak","strong","short","long"):
        yield "paired",case,10000,60,FIRST
    for case in ("coupled","both"):
        yield "lowpairs",case,100,60,FIRST
    for dose in (1000,3000,10000):
        for case in ("coupled","both"):
            yield "speed",case,dose,40,FIRST


def path(job):
    return t.path(job) if job[1] in BASELINES else OUT/"runs"/(label(job)+".npz")


def feedback(case,previous,stimulus,actin):
    """One simultaneous update on six equivalent arms in each cell."""
    L,G,tau=CASES[case]
    u=stimulus*actin**2/(actin**2+.20**2)
    memory=previous+(-np.expm1(-DT/tau))*(u-previous)
    local=memory**2
    remote=np.maximum(0.,local.sum(1,keepdims=True)-local)
    if case=="global":
        # Match mean inhibitory input, erase tip-specific differences.
        remote=np.broadcast_to(remote.mean(1,keepdims=True),remote.shape)
    protection=1.+L*local
    shield=1. if case=="no_shield" else protection
    extend=1./(1.+G*remote/shield)
    retract=1./protection
    return memory,remote,extend,retract


def regulate(ell,phi,goal,angle,extend,retract):
    """Hold heading on growth. Dampen withdrawal and its associated turn.

    The transverse chord term is 2 sqrt(ell*goal) sin((angle-phi)/2).
    During withdrawal scale it by the same fraction as radial retreat.
    Total displacement therefore never exceeds the incoming cap.
    """
    delta=goal-ell
    new=np.where(delta>0.,ell+extend*delta,ell+retract*delta)
    new=np.where(np.where(delta>0.,extend,retract)==1.,goal,new)
    take=(delta<0.)&(retract<1.)
    out=angle.copy()
    if take.any():
        diff=angle[take]-phi[take]
        turn=np.arctan2(np.sin(diff),np.cos(diff))
        x=retract[take]*np.sqrt(goal[take]/new[take])*np.sin(.5*turn)
        out[take]=phi[take]+2.*np.arcsin(np.clip(x,-1.,1.))
    return new,out


def simulate(case,dose,radius,groups,*,steps=720,quantiles=False):
    groups=tuple(groups)
    if case in BASELINES:
        return t.simulate(case,dose,radius,groups,steps=steps,quantiles=quantiles)
    mode="silent" if case=="silent" else "coupled"
    au=ac.au
    inherited=au.p.motion
    n=len(groups)*8
    state=t.Cargo(mode,n,steps)
    memory=np.zeros((n,6))
    extras={k:np.zeros((steps,n,6)) for k in
            ("memory","inhibitor","extend_factor","retract_factor","input_delta","regulated_delta")}
    @contextmanager
    def anchored(module,*args,**kw):
        with inherited(module,*args,**kw):
            original=module.projected_step
            def step(ell,phi,*args,**kwargs):
                nonlocal memory
                goal,angle=original(ell,phi,*args,**kwargs)
                if not state.queued:
                    raise RuntimeError("Receptor and branch update missing")
                _,_,occ,pip=state.proposal
                drive=np.maximum(occ[:,1:7]-occ[:,:1],0.)*pip[:,1:7]/(pip[:,1:7]+.1)
                stim=drive**2/(drive**2+.02**2)
                memory,remote,ext,ret=feedback(case,memory,stim,state.a[:,:6])
                adjusted,heading=regulate(ell,phi,goal,angle,ext,ret)
                for k,val in zip(extras,(memory,remote,ext,ret,goal-ell,adjusted-ell)):
                    extras[k][state.i]=val
                return adjusted,heading
            with patch.object(module,"projected_step",step):
                yield
    # Scoped integration retains the archived receptor, motor and geometry code.
    with patch.object(t,"Cargo",lambda *args:state),patch.object(au.p,"motion",anchored):
        z=t.simulate(mode,dose,radius,groups,steps=steps,quantiles=quantiles)
    if state.i!=steps:
        raise RuntimeError("History length mismatch")
    z.update(extras)
    return z

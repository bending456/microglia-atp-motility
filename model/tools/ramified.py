"""Six primary processes, each with one reversible, locally signaled side branch.

This is a hypothesis test. Branch kinetics are exploratory, not fitted.
Distances in µm, concentrations in µM, times in seconds unless noted.
"""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
import p2feedback as fb
import ramified_geometry as rg
from ramified_signal import TreeMembrane

base=fb.base
p=base.p
FIRST,FRESH=fb.FIRST,fb.FRESH
OUT=Path(__file__).resolve().parents[1]/"results"/"ramified"
# Stimulated sprouting intensity per minute and multiplier on withdrawal rate.
RATES={"branch":(.12,1.), "sparse":(.06,1.), "dense":(.24,1.),
       "fast_loss":(.12,2.), "slow_loss":(.12,.5), "disabled":(0.,0.)}
COLAB_CASES={
    "primary":("original_on","local","branch","sparse","dense","slow_loss","fast_loss"),
    "replication":("original_on","local","branch"),
    "speed":("original_on","local","branch")}


def design():
    for stage,cases in COLAB_CASES.items():
        for dose in ((1000,3000,10000) if stage=="speed" else (10000,)):
            for case in cases:
                yield stage,case,dose,40 if stage=="speed" else 60,FRESH if stage=="replication" else FIRST
    for case in ("disabled","branch"):
        yield "control",case,10000 if case=="disabled" else 0,60,FIRST
    for dose,radius in ((10000,25),(10000,50),(10000,55),(100,60),(1000,60),(3000,60)):
        for case in ("original_on","local","branch"):
            yield "grid",case,dose,radius,FIRST


def label(job):
    cohort,case,dose,radius,groups=job
    return f"{cohort}_{case}_{dose}_{radius}_{groups[0]}"


def branch_random(groups,steps):
    # Predictable independent streams. Extra tips never consume the primary RNG.
    return np.concatenate([np.random.default_rng([539177,g]).random((steps,8,6,4))
                           for g in groups],axis=1)


def propose(case,occ,pip,anchor,p0,d,angle,active,shrinking,draws):
    """Simultaneous updates. Inputs exclude coordinates, source and ranks."""
    birth,loss=RATES[case]
    g=pip[:,1:]/(pip[:,1:]+.1)
    # Equal rules on all shafts. A 0.1 µm seed is paid for by the cell.
    rate=.004+birth*anchor*g[:,:6]
    new=(d==0.) & (draws[:,:,0]<-np.expm1(-rate/12.)) & (birth>0)
    u=draws[:,:,1]
    theta=np.where(new,np.sign(u-.5)*np.deg2rad(25.+80.*np.abs(u-.5)),angle)
    # Retraction is committed, including when the extension motor pauses.
    lig=occ[:,7:]*g[:,6:]
    withdraw=(d>0)&(shrinking | (draws[:,:,2]<-np.expm1(-loss*(.05+.2*(1.-lig))/12.)))
    endpoints=np.r_[0,7:13]
    target,_=fb.activity("local",p0,occ[:,endpoints],pip[:,endpoints])
    jump=-np.expm1(-5./30.)
    prob=np.where(d>0,(1.-jump)*active+jump*target,target)
    on=(d>0)&(~withdraw)&(draws[:,:,3]<prob)
    inc=(2.4/12.)*(.2+.8*g[:,6:])*on
    change=np.where(new,.1,np.where(withdraw,-2.4/12.,inc))
    # The most distal possible junction is 46.25 µm from the soma center.
    goal=np.clip(d+change,0,13.75)
    goal[goal<1.e-9]=0.
    return goal,theta,on,withdraw,target


def allocate(ell,goal,d,dgoal,budget):
    """Share remaining length between ALL positive requests in proportion.

    Release retracted membrane at the next tick. This avoids borrowing from
    another tip whose retraction could still be blocked by a collision.
    """
    room=np.maximum(budget-ell.sum(1)-d.sum(1),0.)
    a,b=np.maximum(goal-ell,0.),np.maximum(dgoal-d,0.)
    total=a.sum(1)+b.sum(1)
    ratio=np.minimum(room/np.maximum(total,1.e-14),1.)[:,None]
    ratio=np.where(((d>0.)|(dgoal>0.)).any(1,keepdims=True),ratio,1.)
    return goal-a*(1.-ratio),dgoal-b*(1.-ratio)


def simulate(case,dose,radius,groups,*,steps=720):
    groups=tuple(groups)
    if case in ("original_on","local"):
        data=fb.simulate(case,dose,radius,groups,steps=steps)
        return {k:data[k] for k in ("soma","tips","enabled","expr","caps","mass_error") if k in data}
    if case not in RATES or not 0<steps<=720:
        raise ValueError("Unsupported condition")
    f=p.f
    n=8*len(groups)
    seeds=[70000+g for g in groups]
    spec=base.motor._motor(False,False)
    read=base.motor._reader("focal" if dose else "zero",dose,radius)
    soma=np.vstack([f.positions(radius) for g in groups])
    mp=f.params("adapted")
    mo=f.projected_params(w_rep=2.,allow_transitions=False,tnf_on=False,ell_min=5.,tau_expr=np.inf)
    poses,noise,expression=zip(*(p.initial(g) for g in groups))
    draws=np.concatenate([block[:steps] for block in noise],axis=1)
    rands=branch_random(groups,steps)
    start=np.vstack(poses)
    expr=np.concatenate(expression)
    phi=start[:,9:]
    geometry=p.Clear(8)
    ell=geometry.start(soma,np.maximum(start[:,3:9],mo.ell_min),phi)
    signal=TreeMembrane(mp,mo,expr.copy(),ell.copy(),dose)
    sensor=f.Integrated(mp,mo,seeds[0],tau=30.,cfg=base.motor.Patches())
    sensor.rng=[p.BlockRandom([np.random.default_rng([811,s,i]) for s in seeds]) for i in (0,1)]
    l0=np.array([[mo.ell0[0]]])
    sd=np.array([[mo.ell_sd[0]]])
    lmax,budget=mo.ell_max[0],mo.K*mo.ell0[0]*mo.Ltot_fac
    assert lmax==60 and budget==240
    caps=np.vstack([f.limits(s,spec.motor,8) for s in seeds])
    tips=np.empty((steps+1,n,6,2))
    length=np.zeros((steps+1,n,6))
    angle=np.zeros_like(length)
    shrinking=np.zeros_like(length,dtype=bool)
    active=np.zeros_like(shrinking)
    branch_target=np.empty((steps,n,6))
    obs={k:np.empty((steps,n,13)) for k in ("occ","pip","surface12")}
    anchors=np.empty_like(branch_target)
    flags=[]
    original=base.km.response
    def response(atp,cfg):
        if cfg.requested or cfg.priority:
            raise ValueError("Motor override")
        basal,amp=original(atp,cfg)
        return fb.activity("local",basal,signal.occ[:,:7],signal.pip[:,:7])[0],amp
    with ExitStack() as ctx:
        for mod in (p,p.pm,base.km,base.md):
            ctx.enter_context(patch.object(mod,"leader",side_effect=AssertionError("arm ranking")))
        ctx.enter_context(patch.object(p.pm,"reserve_growth",side_effect=AssertionError("priority")))
        ctx.enter_context(patch.object(base.km,"response",response))
        ctx.enter_context(p.streams(seeds))
        ctx.enter_context(p.motion(f.sr,seeds[0],spec.motor,spec=spec,trace=flags))
        ctx.enter_context(f.correlated(f.sr,seeds[0],spec.motor.motor.memory))
        for i in range(steps):
            offsets=f.offset(ell,phi)
            xy=soma[:,None]+offsets
            tips[i]=xy-f.focal.CENTER
            points=np.concatenate([soma[:,None],xy],axis=1).reshape(-1,2)
            sites=sensor.sample(points,mp.atp_rel,lambda pts:read(i,pts))
            smp={k:v.reshape(n,7) for k,v in sites.items()}
            sample=base.motor._shaft_reader(read,i,soma,offsets,ell,mo.R_soma)
            d=length[i]
            fork,end=rg.endpoints(offsets,d,angle[i])
            xyz=(soma[:,None]+fork)[:,:,None,:]+(end-fork)[:,:,None,:]*np.array([1./6,.5,1.])[None,None,:,None]
            ligand=read(i,xyz)[:2]
            sa,sr=signal(ell,smp,sample,d,ligand)
            for k in obs:
                obs[k][i]=getattr(signal,k)
            anchors[i]=signal.anchor
            p0=original(smp["A"][:,:1],spec.motor.motor)[0]
            dg,theta,on,withdraw,branch_target[i]=propose(case,signal.occ,signal.pip,
                signal.anchor,p0,d,angle[i],active[i],shrinking[i],rands[i])
            goal,ang=f.sr.projected_step(ell,phi,sa,sr,smp,l0,sd,lmax,mo,mp,5.,
                                          draws[i,:,:6],draws[i,:,6:])
            if d.any() or dg.any():
                goal,dg=allocate(ell,goal,d,dg,budget)
                dg[dg<1.e-8]=0.
            _,le,ph=geometry.advance(soma,offsets,soma,goal,ang,budget-d.sum(1),lmax=lmax)
            if d.any() or dg.any():
                before=f.offset(le,ph)
                accepted,fresh=rg.guard(soma,offsets,before,d,dg,theta,caps)
                same=(accepted==before).all(-1)
                ell=np.where(same,le,np.hypot(accepted[...,0],accepted[...,1]))
                phi=np.where(same,ph,np.arctan2(accepted[...,1],accepted[...,0]))
                length[i+1]=fresh
                angle[i+1]=np.where(fresh>0,theta,0.)
                shrinking[i+1]=withdraw&(fresh>0)
                active[i+1]=on&(fresh>0)
            else:
                ell,phi=le,ph
            if np.max(ell.sum(1)+length[i+1].sum(1))>budget+1.e-7:
                raise ValueError("Tree exceeded cell budget")
    tips[-1]=soma[:,None]+f.offset(ell,phi)-f.focal.CENTER
    return dict(soma=soma-f.focal.CENTER,tips=tips,expr=expr,caps=caps,enabled=np.asarray(flags),
        mass_error=np.array(signal.mass_error),length=length,angle=angle,shrinking=shrinking,
        daughter_enabled=active,branch_target=branch_target,anchor=anchors,**obs)

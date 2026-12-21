"""Activity-dependent motor transport and competitive membrane delivery.

All decisions use local activity, the inherited proposal and a per-cell budget.
No source location, winner, distance to target or absolute arm ID is supplied.
"""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import competition as c
from competition import ac, FIRST, FRESH, PAIRED, label, DT, READY, TURNOVER, ACTIN_CAP, MOTOR_CAP

OUT=c.OUT.parent/"transport"
COLAB_CASES={"primary":("original_on","combined","transport","delivery","coupled"),
             "replication":("original_on","combined","coupled"),
             "paired":("combined","bulk","coupled"),"control":("silent",)}
BASELINES=("original_on","combined")
CASES={"transport":(1.,0.),"delivery":(0.,1.),"coupled":(1.,1.),"bulk":(1.,0.),
       "silent":(1.,1.),"weak":(.5,.5),"strong":(2.,2.),"disabled":(0.,0.),
       "refill":(1.,0.),"fixed":(1.,1.)}
TAU=30.
HALF=.08
SUPPLY=4.
PREFERENCE=8.


def design():
    for stage,cases in COLAB_CASES.items():
        for case in cases:
            yield stage,case,0 if stage=="control" else 10000,60,FRESH if stage=="replication" else FIRST
    for case in ("transport","delivery","weak","strong","refill","fixed"):
        yield "paired",case,10000,60,FIRST
    for case in ("combined","bulk","coupled"):
        yield "freshpairs",case,10000,60,FRESH
    for case in ("combined","coupled"):
        yield "lowpairs",case,100,60,FIRST
    for dose in (1000,3000,10000):
        for case in ("combined","coupled"):
            yield "speed",case,dose,40,FIRST


def path(job):
    return c.path(job) if job[1] in BASELINES else OUT/"runs"/(label(job)+".npz")


def route(need,ready,weights):
    """Split available membrane in proportion to unmet need times affinity.

    Reallocate surplus from saturated tips without resolving ties by index.
    """
    total=need.sum(-1)
    if weights is None:
        return need*np.minimum(1.,ready/np.maximum(total,1.e-30))[:,None]
    limited=total>ready
    out=need.copy()
    if limited.any():
        q=need[limited]
        w=weights[limited]*q
        left=ready[limited].copy()
        # Saturated tips exit. The rest keep the original relative weights.
        free=q>0.
        for _ in range(q.shape[1]+1):
            cur=w*free
            proposed=cur*(left/np.maximum(cur.sum(1),1.e-30))[:,None]
            sat=free&(proposed>q)
            if not sat.any():
                break
            free&=~sat
            left=np.maximum(0.,left-(sat*q).sum(1))
        else:
            raise ArithmeticError("Membrane allocation did not converge")
        out[limited]=np.where(free,proposed,q)
    return out


class Cargo(c.Resources):
    def __init__(self,mode,n,steps):
        super().__init__("combined",n,steps)
        self.mode=mode
        self.motor,self.delivery=CASES[mode]
        self.filtered=np.zeros_like(self.m)
        self.records.update({k:np.zeros_like(self.records["request"]) for k in
                             ("original","engaged","need")})
        self.records["supply_factor"]=np.zeros_like(self.records["ready"])
        self.limit=None

    def constrain(self,ell,goal):
        if not self.queued:
            raise RuntimeError("Missing branch proposal")
        self.queued=False
        d,dg,occ,pip=self.proposal
        pos=np.concatenate((ell,d),axis=1)
        self.ledger(pos)
        delta=np.concatenate((goal-ell,dg-d),axis=1)
        ask=np.maximum(delta,0.)
        live=np.concatenate((np.ones_like(ell,dtype=bool),(d>0.)|(dg>0.)),axis=1)
        drive=np.maximum(0.,occ[:,1:]-occ[:,:1])*pip[:,1:]/(pip[:,1:]+.1)
        s=drive**2/(drive**2+.02**2)
        self.a,self.af,self.m,self.mf=c.proteins(self.a,self.af,self.m,self.mf,
                                                  s,np.minimum(ask/.25,1.),live)
        # The activated fraction of local motors follows a first-order lag.
        # A disappeared daughter does not retain a transport signal.
        self.filtered+=-np.expm1(-DT/TAU)*(s-self.filtered)
        self.filtered*=live
        engaged=self.m*self.filtered
        effort=engaged/(engaged+HALF)
        if self.mode=="bulk":
            # Equalize the drive across tips at the same total raw extra request.
            effort=(ask*effort).sum(1,keepdims=True)/np.maximum(ask.sum(1,keepdims=True),1.e-30)
        factor=1.+SUPPLY*self.motor*engaged.sum(1)
        if self.mode=="fixed":
            factor=np.ones_like(factor)
        q=ask.copy()
        if self.motor and self.mode!="refill":
            q=ask*(1.+self.motor*effort)
            if self.limit is not None:
                # Keep the inherited angle and the exact tip chord speed ceiling.
                q[:,:6]=np.minimum(q[:,:6],np.maximum(ask[:,:6],self.limit))
            q[:,:6]=np.minimum(q[:,:6],np.maximum(0.,60.-ell))
            # Daughter births stay at 0.1 micrometres. Existing daughters
            # retain the old 2.4 micrometre/min extension ceiling.
            q[:,6:]=np.where(d>0.,np.minimum(q[:,6:],np.minimum(.2,np.maximum(0.,13.75-d))),ask[:,6:])
        need=np.minimum(np.minimum(q,ACTIN_CAP*self.a),MOTOR_CAP*self.m)
        moved=np.minimum(self.internal,np.maximum(READY-self.ready,0.)*(-np.expm1(-DT/TURNOVER*factor)))
        self.ready+=moved
        self.internal-=moved
        weights=1.+PREFERENCE*self.delivery*s*s if self.delivery else None
        allow=route(need,self.ready,weights)
        self.error=max(self.error,abs(self.af+self.a.sum(1)-1.).max(),
                       abs(self.mf+self.m.sum(1)-1.).max(),
                       abs(allow.sum(1)-np.minimum(need.sum(1),self.ready)).max(),
                       (allow-need).max(),-allow.min())
        for k,z in dict(actin=self.a,motors=self.m,polymer_free=self.af,motor_free=self.mf,
                        ready=self.ready,internal=self.internal,request=q,approved=allow,
                        stimulus=s,mobilized=moved,original=ask,engaged=engaged,need=need,
                        supply_factor=factor).items():
            self.records[k][self.i]=z
        self.i+=1
        dg[:]=np.where(delta[:,6:]>0.,d+allow[:,6:],dg)
        return np.where(delta[:,:6]>0.,ell+allow[:,:6],goal)


def simulate(case,dose,radius,groups,*,steps=720,quantiles=False):
    groups=tuple(groups)
    if case in BASELINES:
        return c.simulate(case,dose,radius,groups,steps=steps,quantiles=quantiles)
    state=Cargo(case,8*len(groups),steps)
    au=ac.au
    old_motion=au.p.motion
    spec=au.base.motor._motor(False,False)
    caps=np.vstack([au.p.f.limits(70000+g,spec.motor,8) for g in groups])/12.
    @contextmanager
    def limited(module,*args,**kwargs):
        with old_motion(module,*args,**kwargs):
            proj=module.projected_step
            def step(ell,phi,*args,**kwargs):
                goal,angle=proj(ell,phi,*args,**kwargs)
                cross=ell*np.sin(angle-phi)
                # Largest nonnegative radial growth at this angle with
                # |new tip - old tip| <= caps, by the law of cosines.
                state.limit=np.maximum(0.,np.sqrt(np.maximum(0.,caps*caps-cross*cross))
                                       -2.*ell*np.sin(.5*(angle-phi))**2)
                return goal,angle
            with patch.object(module,"projected_step",step):
                yield
    with patch.object(c,"Resources",lambda *args:state),patch.object(au.p,"motion",limited):
        return c.simulate("silent" if case=="silent" else "combined",dose,radius,groups,
                          steps=steps,quantiles=quantiles)


"""Finite protrusion resources, with the existing P2Y12/Ca/vesicle and branch solver.

The feedback path has no arm rank, target location or leader state. The same
rates apply to every cell. Code outside this module still implements movement,
bending, retraction, contacts, chemistry and all original stochastic switches.
"""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import vesicle as v
from vesicle import ac, FIRST, FRESH, PAIRED, label

OUT=v.OUT.parent/"competition"
COLAB_CASES={"primary":("original_on","vesicle","actin","membrane","motor","combined"),
             "replication":("original_on","vesicle","combined"),
             "paired":("vesicle","combined"),"control":("silent",)}
# Each subset uses exactly the same parameters as the all-resource case.
MASKS={"actin":"A","motor":"P","membrane":"L","actin_motor":"AP",
       "actin_membrane":"AL","motor_membrane":"PL","combined":"APL",
       "silent":"APL","tight":"APL","loose":"APL","uniform":"APL","disabled":""}
DT=5.
BUDGET=240.
READY=3.
TURNOVER=60.
ACTIN_CAP=1.20
MOTOR_CAP=1.50


def design():
    for stage,cases in COLAB_CASES.items():
        for case in cases:
            yield stage,case,0 if stage=="control" else 10000,60,FRESH if stage=="replication" else FIRST
    for stage,groups,dose in (("freshpairs",FRESH,10000),("lowpairs",FIRST,100)):
        for case in ("vesicle","combined"):
            yield stage,case,dose,60,groups
    for case in ("actin","membrane","motor","actin_motor","actin_membrane","motor_membrane",
                 "tight","loose","uniform"):
        yield "paired",case,10000,60,FIRST
    for dose in (1000,3000,10000):
        for case in ("vesicle","combined"):
            yield "speed",case,dose,40,FIRST


def path(job):
    return v.path(job) if job[1] in ("original_on","vesicle") else OUT/"runs"/(label(job)+".npz")


def bind(bound,free,affinity,off,on,live):
    """Release then rebind. Each pool is conserved within a single cell."""
    returned=bound*np.where(live,-np.expm1(-DT/off),1.)
    available=free+returned.sum(1)
    total=affinity.sum(1)
    used=available*(-np.expm1(-DT*total/on))
    w=affinity/np.maximum(total[:,None],1.e-30)
    return bound-returned+used[:,None]*w,available-used


def proteins(a,af,m,mf,activity,intent,live,uniform=False):
    """Local actin assembly is cooperative. Motors bind in response to local work."""
    if uniform:
        aa=mm=live.astype(float)
    else:
        seed=a*a/(a*a+.20**2)
        aa=live*(.025+(.55*activity+.45*intent)*(.35+3.*seed))
        mm=live*(.025+.30*activity+.70*intent)
    return (*bind(a,af,aa,45.,20.,live),*bind(m,mf,mm,25.,10.,live))


def cap_slide(old,le,ph,orig,approved):
    """Keep a collision slide from buying extra length by redirecting a turn.

    The soma is stationary. Shortening the displacement along its chord keeps
    the old and new separating half-planes feasible. Convexity of the norm
    bounds the resulting extension. The branch guard still runs afterwards.
    """
    diff=le-orig
    over=diff>approved+1.e-10
    if over.any():
        new=le[over,None]*np.stack((np.cos(ph[over]),np.sin(ph[over])),axis=1)
        fixed=old[over]+(new-old[over])*(approved[over]/diff[over])[:,None]
        le[over]=np.hypot(fixed[:,0],fixed[:,1])
        ph[over]=np.arctan2(fixed[:,1],fixed[:,0])
    return int(over.sum())


class Resources:
    def __init__(self,case,n,steps):
        self.mask=MASKS[case]
        self.scale={"tight":.65,"loose":1.5}.get(case,1.)
        self.uniform=case=="uniform"
        self.a=np.zeros((n,12))
        self.a[:,:6]=.75/6.
        self.m=self.a.copy()
        self.af=np.full(n,.25)
        self.mf=self.af.copy()
        self.i=0
        self.error=0.
        self.slides=0
        self.previous=None
        self.records={k:np.zeros((steps,n,12)) for k in
                      ("actin","motors","request","approved","stimulus")}
        self.records.update({k:np.zeros((steps,n)) for k in
            ("ready","internal","polymer_free","motor_free","inserted","recycled","mobilized")})

    def ledger(self,current):
        # Charge only growth accepted by the collision solver. Retraction goes
        # first to internal stores and cannot finance the same interval.
        total=current.sum(1)
        if self.previous is None:
            self.ready=np.minimum(BUDGET-total,READY*self.scale)
            self.internal=BUDGET-total-self.ready
        else:
            delta=current-self.previous
            if self.mask and (delta-self.records["approved"][self.i-1]).max()>1.e-8:
                raise ArithmeticError("Growth exceeded tip allocation")
            ins=np.maximum(delta,0.).sum(1)
            back=np.maximum(-delta,0.).sum(1)
            self.records["inserted"][self.i-1]=ins
            self.records["recycled"][self.i-1]=back
            if "L" in self.mask:
                self.ready-=ins
                self.internal+=back
                if self.ready.min() < -1.e-7:
                    raise ArithmeticError("Overdrawn deployable membrane")
                self.ready=np.maximum(self.ready,0.)
            else:
                self.ready=np.minimum(BUDGET-total,READY*self.scale)
                self.internal=BUDGET-total-self.ready
        if self.internal.min() < -1.e-7:
            raise ArithmeticError("Membrane outside the structural budget")
        self.error=max(self.error,abs(total+self.ready+self.internal-BUDGET).max())
        self.previous=current

    def constrain(self,ell,goal):
        if not self.queued:
            raise RuntimeError("Missing daughter proposal")
        self.queued=False
        d,dg,occ,pip=self.proposal
        cur=np.concatenate((ell,d),axis=1)
        self.ledger(cur)
        change=np.concatenate((goal-ell,dg-d),axis=1)
        ask=np.maximum(change,0.)
        live=np.concatenate((np.ones_like(ell,dtype=bool),(d>0.)|(dg>0.)),axis=1)
        drive=np.maximum(0.,occ[:,1:]-occ[:,:1])*pip[:,1:]/(pip[:,1:]+.1)
        activity=drive**2/(drive**2+.02**2)
        intent=np.minimum(ask/.25,1.)
        self.a,self.af,self.m,self.mf=proteins(self.a,self.af,self.m,self.mf,
                                               activity,intent,live,self.uniform)
        self.error=max(self.error,abs(self.af+self.a.sum(1)-1.).max(),
                       abs(self.mf+self.m.sum(1)-1.).max())
        allow=ask.copy()
        if "A" in self.mask:
            allow=np.minimum(allow,ACTIN_CAP*self.scale*self.a)
        if "P" in self.mask:
            allow=np.minimum(allow,MOTOR_CAP*self.scale*self.m)
        moved=np.zeros(len(ell))
        if "L" in self.mask:
            moved=np.minimum(self.internal,np.maximum(READY*self.scale-self.ready,0.)*(-np.expm1(-DT/TURNOVER)))
            self.ready+=moved
            self.internal-=moved
            allow*=np.minimum(1.,self.ready/np.maximum(allow.sum(1),1.e-30))[:,None]
        for k,z in dict(actin=self.a,motors=self.m,polymer_free=self.af,motor_free=self.mf,
                        ready=self.ready,internal=self.internal,request=ask,approved=allow,
                        stimulus=activity,mobilized=moved).items():
            self.records[k][self.i]=z
        self.i+=1
        # Retractions, turning and pauses are inherited unchanged.
        dg[:]=np.where(change[:,6:]>0.,d+allow[:,6:],dg)
        return np.where(change[:,:6]>0.,ell+allow[:,:6],goal)

    def finish(self,z):
        last=np.linalg.norm(z["tips"][-1]-z["soma"][:,None],axis=-1)
        self.ledger(np.concatenate((last,z["length"][-1]),axis=1))
        if self.i!=len(z["enabled"]) or self.error>1.e-8 or not np.isfinite(self.error):
            raise ArithmeticError("Invalid resource trajectory")
        z.update(self.records,competition_error=float(self.error),capped_slides=self.slides)


def simulate(case,dose,radius,groups,*,steps=720,quantiles=False):
    """Wrap the bounded motion proposal before the shared geometry checks."""
    if case in ("original_on","vesicle"):
        return v.simulate(case,dose,radius,groups,steps=steps,quantiles=quantiles)
    groups=tuple(groups)
    r=Resources(case,len(groups)*8,steps)
    r.queued=False
    au=ac.au
    class BoundedClear(au.p.Clear):
        def advance(self,soma,offset,soma_new,*args,**kwargs):
            s,le,ph=super().advance(soma,offset,soma_new,*args,**kwargs)
            if r.mask:
                if not np.array_equal(soma,s):
                    raise ValueError("Moving soma")
                r.slides+=cap_slide(offset,le,ph,r.previous[:,:6],
                                    r.records["approved"][r.i-1,:,:6])
            return s,le,ph
    proposal,motion=au.propose,au.p.motion
    def prepare(mode,occ,pip,anchor,p0,d,*args):
        if r.queued:
            raise RuntimeError("Duplicate proposal")
        result=proposal(mode,occ,pip,anchor,p0,d,*args)
        r.proposal=(d,result[0],occ,pip)
        r.queued=True
        return result
    @contextmanager
    def bounded(module,*args,**kw):
        with motion(module,*args,**kw):
            original=module.projected_step
            def step(ell,phi,*args,**kwargs):
                goal,angle=original(ell,phi,*args,**kwargs)
                return r.constrain(ell,goal),angle
            with patch.object(module,"projected_step",step):
                yield
    with patch.object(au,"propose",prepare),patch.object(au.p,"motion",bounded),patch.object(au.p,"Clear",BoundedClear):
        z=v.simulate("silent" if case=="silent" else "vesicle",dose,radius,groups,
                     steps=steps,quantiles=quantiles)
    r.finish(z)
    return z

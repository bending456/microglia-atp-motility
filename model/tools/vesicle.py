"""ATP cargo recruitment, docking and depletion in a ramified microglial cell.

Store fractions use whole-cell capacity as one. Tip selection uses no arm ID,
coordinates, distance to the source, growth, ranks or knowledge of future Ca.
Only release can affect signaling, through the existing extracellular field.
"""
from unittest.mock import patch
import numpy as np
import armca as ac
from armca import FIRST, FRESH, PAIRED, label, f

OUT = ac.OUT.parent/"vesicle"
# gain of local biochemical recruitment and exchange timescale (s)
PARAM = {"vesicle":(4.,60.), "neutral":(0.,60.), "fast":(4.,15.),
         "slow":(4.,180.), "strong":(16.,60.), "silent":(4.,60.)}
MAIN = ("original_on","arm","neutral","vesicle")
COLAB_CASES = {"primary":MAIN,"replication":MAIN,"paired":MAIN[1:],"control":("silent",)}


def design():
    for stage,cases in COLAB_CASES.items():
        for case in cases:
            yield stage,case,0 if stage=="control" else 10000,60,FRESH if stage=="replication" else FIRST
    for stage,groups,dose in (("freshpairs",FRESH,10000),("lowpairs",FIRST,100)):
        for case in MAIN[1:]:
            yield stage,case,dose,60,groups
    for case in ("fast","slow","strong"):
        yield "paired",case,10000,60,FIRST
    for dose in (1000,3000,10000):
        for case in ("arm","vesicle"):
            yield "speed",case,dose,40,FIRST


def path(job):
    return (ac.OUT if job[1] in ("original_on","arm") else OUT)/"runs"/(label(job)+".npz")


def weights(d,occ,pip,beta):
    """Tip demand uses the previous interval's existing P2Y12 and PIP3 signals."""
    w=np.concatenate((np.ones_like(d),d/(d+2.)),axis=1)
    if beta and occ is not None:
        u=np.maximum(occ[:,1:]-occ[:,:1],0.)*pip[:,1:]/(pip[:,1:]+.1)
        w*=1.+beta*u**2/(u**2+.02**2)
    return w/w.sum(1,keepdims=True)


def transport(x,r,w,seconds,tau):
    """Exact exchange for constant weights. dx/dt=(w*r-x)/tau, dr/dt=(sum(x)-r)/tau."""
    a=-np.expm1(-seconds/tau)
    d=x.sum(1)
    # Total delivered at the end, after accounting for return during the interval.
    delivery=.5*a*(a*d+(2.-a)*r)
    return (1.-a)*x+w*delivery[:,None], r+.5*a*(2.-a)*(d-r)


def advance(s,r,x,w,gates,tau,dt=f.DT):
    """Symmetric splitting. The local gate acts on docked ATP alone at tips."""
    # Recover the remaining cargo of retracted daughters before refilling.
    absent=w==0.
    r=r+np.where(absent,x,0.).sum(1)
    x=np.where(absent,0.,x)
    refill=-np.expm1(-dt/(2.*f.REFILL))
    def fill(s,r,x):
        ds=refill*np.maximum(.5-s,0.)
        dr=refill*np.maximum(.5-r-x.sum(1),0.)
        return s+ds,r+dr,ds+dr
    s,r,restored=fill(s,r,x)
    x,r=transport(x,r,w,dt/2.,tau)
    emitted=np.column_stack((s,x))*(-np.expm1(-dt*f.QMAX/f.POOL*gates))
    s=s-emitted[:,0]
    x,r=transport(x-emitted[:,1:],r,w,dt/2.,tau)
    s,r,more=fill(s,r,x)
    return s,r,x,emitted*(f.POOL/dt),(restored+more)*f.POOL


class VesicleField(ac.ArmField):
    def __init__(self,case,sensor,background,n,steps,rest,limit):
        super().__init__("arm",sensor,background,n,steps,rest,limit)
        self.beta,self.tau=PARAM[case]
        x=self.data
        x.update(docked=np.zeros((steps+1,n,12)),somatic=np.zeros((steps+1,n)),
                 reserve=np.zeros((steps+1,n)),recruitment=np.zeros((steps,n,12)))
        x["somatic"][0]=.5
        x["reserve"][0]=.25
        x["docked"][0,:,:6]=.25/6.

    def begin(self,i,sites,d):
        if self.step+1!=i or sites.shape!=(self.n,13,2) or d.shape!=(self.n,6):
            raise ValueError("Inconsistent release clock")
        self.step=i
        z=self.data
        w=weights(d,self.sensor.occ if i else None,self.sensor.pip if i else None,self.beta)
        z["recruitment"][i]=w
        g=z["site_gate"][i]
        s,r,x,flow,added=advance(z["somatic"][i],z["reserve"][i],z["docked"][i],w,g,self.tau)
        z["somatic"][i+1],z["reserve"][i+1],z["docked"][i+1]=s,r,x
        z["pool"][i+1]=s+r+x.sum(1)
        z["refill"][i]=added
        z["flux"][i]=flow
        # Keep the archived demand diagnostic separate from actual ATP flux.
        z["gate"][i]=ac.demands(g,d).sum(1)
        self.history[:,1:]=self.history[:,:-1].copy()
        self.history[:,0,:,:2]=sites
        self.history[:,0,:,2]=flow
        z["sources"][i]=f.sample(self.history,sites,True)
        z["background"][i]=np.stack(self.base(i,sites)[:2],axis=-1)


def simulate(case,dose,radius,groups,*,steps=720,quantiles=False):
    """Each simulation runs in a separate process if invoked concurrently."""
    if case in ("original_on","arm"):
        return ac.simulate(case,dose,radius,groups,steps=steps,quantiles=quantiles)
    if case not in PARAM:
        raise ValueError(case)
    def build(_, *args):
        return VesicleField(case,*args)
    with patch.object(ac,"ArmField",build):
        z=ac.simulate("arm",dose,radius,groups,steps=steps,quantiles=quantiles)
    balance=f.POOL*np.diff(z["pool"],axis=0)+f.DT*z["flux"].sum(2)-z["refill"]
    if (not np.isfinite(balance).all() or np.abs(balance).max()>1.e-8 or
        np.any(z["flux"][:,:,7:][z["length"][:-1]==0.]) or
        any(z[k].min() < -1.e-12 for k in ("somatic","docked","reserve","flux"))):
        raise ArithmeticError("ATP budget or source location failure")
    return z

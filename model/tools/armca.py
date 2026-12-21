"""Arm-specific Ca-dependent ATP secretion in the existing branching model.

A local cytosolic Ca domain controls each tip's release gate. Only its
extracellular ATP/ADP can feed back into signaling and motion. The original
bulk-calcium field remains as a separate comparator and soma signal.
"""
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import autocrine as au
import autocrine_field as f
from autocrine import FIRST,FRESH,label,p,rg,TreeMembrane
from autocrine_quantiles import quantile
from armca_signal import ArmSignal

OUT=au.OUT.parent/"armca"
# Time constant in seconds for tip Ca relaxation toward shared cytosolic Ca.
TAU={"arm":5.,"pooled":5.,"fast":1.,"slow":20.,"silent":5.}
COLAB_CASES={"primary":("original_on","branch","mixed","arm","pooled","fast","slow"),
             "replication":("original_on","mixed","arm"),
             "paired":("mixed","arm"),"control":("silent",)}
PAIRED={"paired","freshpairs","lowpairs"}


def design():
    for stage,cases in COLAB_CASES.items():
        for case in cases:
            yield stage,case,0 if stage=="control" else 10000,60,FRESH if stage=="replication" else FIRST
    for stage,groups,dose in (("freshpairs",FRESH,10000),("lowpairs",FIRST,100)):
        for case in ("mixed","arm"):
            yield stage,case,dose,60,groups
    for dose in (1000,3000,10000):
        yield "speed","arm",dose,40,FIRST
    yield "paired","pooled",10000,60,FIRST


def demands(gate,d,pooled=False):
    """Fixed release capacity shares times the individual release gates.
    Gates have no access to which arm is nearest the source or leading.
    """
    weights=f.split(d,.5)
    u=weights*gate
    if pooled:
        # Within a given step preserve the cell total and soma request,
        # distributing the tip total in proportion to baseline capacity.
        u[:,1:]=weights[:,1:]*(2.*u[:,1:].sum(1,keepdims=True))
    return u


class ArmField(f.OwnField):
    def __init__(self,case,sensor,background,n,steps,rest,limit):
        super().__init__("mixed",background,n,steps,rest,limit)
        self.sensor=sensor
        self.pooled=case=="pooled"
        self.data["local_ca"]=np.zeros((steps,n,12))
        self.data["site_gate"]=np.zeros((steps+1,n,13))

    def begin(self,i,sites,d):
        if self.step+1!=i or sites.shape!=(self.n,13,2) or d.shape!=(self.n,6):
            raise ValueError("Inconsistent release clock")
        self.step=i
        x=self.data
        # A new daughter samples Ca before its first possible release.
        # Absent daughters have zero capacity and immediately stop emitting.
        wanted=demands(x["site_gate"][i],d,self.pooled)
        r=wanted.sum(1)
        x["gate"][i]=r
        q=x["pool"][i]
        k=1./f.REFILL+r*f.QMAX/f.POOL
        eq=1./(f.REFILL*k)
        mean=eq+(q-eq)*(-np.expm1(-k*f.DT)/(k*f.DT))
        x["pool"][i+1]=eq+(q-eq)*np.exp(-k*f.DT)
        x["refill"][i]=f.DT*(1.-mean)*f.POOL/f.REFILL
        x["flux"][i]=f.QMAX*mean[:,None]*wanted
        self.history[:,1:]=self.history[:,:-1].copy()
        self.history[:,0,:,:2]=sites
        self.history[:,0,:,2]=x["flux"][i]
        x["sources"][i]=f.sample(self.history,sites,True)
        x["background"][i]=np.stack(self.base(i,sites)[:2],axis=-1)

    def finish(self,i,ca):
        x=self.data
        x["ca"][i]=ca
        local=self.sensor.local_ca
        x["local_ca"][i]=local
        concentrations=np.column_stack((ca,local))
        act=np.maximum(0.,f.hill(concentrations)-self.h0)/self.normalize
        # Ignore arithmetic roundoff at the nominal 0.08 µM resting state.
        act[concentrations<=self.rest+1.e-12]=0.
        next_gate=act+(x["site_gate"][i]-act)*np.exp(-f.DT/f.TAU)
        next_gate[:,7:]*=(local[:,6:]>0.)
        x["site_gate"][i+1]=next_gate


def simulate(case,dose,radius,groups,*,steps=720,quantiles=False):
    """Use the archived driver with scoped signal and source substitutions.
    Separate processes are required for parallel simulations.
    """
    with ExitStack() as stack:
        if quantiles:
            stack.enter_context(patch.object(p.BlockRandom,"binomial",quantile))
        if case in ("original_on","mixed","branch"):
            return au.simulate(case,dose,radius,groups,steps=steps)
        if case not in TAU:
            raise ValueError(case)
        signal=None
        def build(*args,**kw):
            nonlocal signal
            signal=ArmSignal(*args,tau=TAU[case],**kw)
            return signal
        def field(_, *args):
            return ArmField(case,signal,*args)
        stack.enter_context(patch.object(au,"TreeMembrane",build))
        stack.enter_context(patch.object(au,"OwnField",field))
        data=au.simulate("mixed",dose,radius,groups,steps=steps)
        data["gate"][-1]=demands(data["site_gate"][-1],data["length"][-1],case=="pooled").sum(1)
        if dose==0 and np.any(data["flux"]):
            raise ArithmeticError("Spurious release at rest")
        return data


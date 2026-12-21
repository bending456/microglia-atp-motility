"""Own-cell ATP and ADP increments for a fixed five-second chemistry step.

Each emitter is a normalized 3D Gaussian centered at a membrane-site proxy
in the cell plane. Advection, boundaries and between-cell signaling omitted.
"""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

SOURCES=("autocrine_field.c",)
@lru_cache(None)
def library():
    root = Path(os.getenv("LOCALAPPDATA", tempfile.gettempdir()))/"MicrogliaModels/validation-build"
    root.mkdir(parents=True, exist_ok=True)
    sources = {k:Path(__file__).with_name(k).read_bytes() for k in SOURCES}
    digest = sha256(b"".join(sources.values())).hexdigest()[:24]
    dest = root/("autocrine-"+digest+(".dll" if os.name == "nt" else ".so"))
    if not dest.exists():
        compiler = os.getenv("CC") or shutil.which("cc") or str(root/"ziglang/zig.exe")
        cmd, env = [compiler], os.environ.copy()
        if Path(compiler).stem == "zig":
            cmd.append("cc")
            env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(root/"cache"))
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            for name, data in sources.items():
                (Path(tmp)/name).write_bytes(data)
            subprocess.run(cmd+["-O3", "-std=c99", "-ffp-contract=off", "-fPIC", "-shared",
                                SOURCES[0], "-lm", "-o", dest.name], cwd=tmp, env=env, check=True)
            try:
                os.link(Path(tmp)/dest.name, dest)
            except FileExistsError:
                pass
    dll = ct.CDLL(str(dest))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    dll.sample_autocrine.argtypes=[ct.c_int]*4+[ct.c_double,ct.c_int]+[ptr]*4
    dll.sample_autocrine.restype=ct.c_int
    return dll


from turnover_field import D,TISSUE
from exposure_field import FIT

KA,KB=100.*FIT[0]/TISSUE.Km_atp,100.*FIT[1]/TISSUE.Km_adp
DT=5.
DR=.1
LAGS=8
# A 5 µm effective layer converts the old 2D relay to an exploratory 3D scale.
QMAX=5000.*5.
POOL=30000.*5.
REFILL,TAU,HALF=600.,20.,.2
# Relative strength, fraction from soma. Total capacity is fixed across locations.
MODES={"branch":(0.,.5),"silent":(1.,.5),"soma":(1.,1.),"tips":(1.,0.),
       "mixed":(1.,.5),"weak":(.25,.5),"strong":(4.,.5),"zero_off":(0.,.5)}


@lru_cache(None)
def table():
    """Averaged causal impulse response per unit rate over each source bin.
    Integrating over source and measurement intervals gives triangular weights.
    Subdivide near zero to resolve the narrowest source at early times.
    """
    x,w=np.polynomial.legendre.leggauss(32)
    r2=(np.arange(1501)*DR)**2
    out=np.zeros((LAGS,2,len(r2),2))
    cuts=[0.,.002,.01,.05,.25,1.]+[DT*i for i in range(1,LAGS+1)]
    for lo,hi in zip(cuts,cuts[1:]):
        t=lo+.5*(hi-lo)*(x+1.)
        a=np.exp(-KA*t)
        b=KA/(KB-KA)*a*(-np.expm1(-(KB-KA)*t))
        for kind,sigma in enumerate((2.5,1.)):
            var=sigma**2+2.*D*t
            g=np.exp(-.5*r2[:,None]/var)/(2.*np.pi*var)**1.5
            for lag in range(LAGS):
                h=np.maximum(0.,1.-np.abs(t/DT-lag))
                if h.any():
                    out[lag,kind]+=g@((.5*(hi-lo)*h*w)[:,None]*np.stack([a,b],axis=1))
    out.flags.writeable=False
    return out


def sample(history,points,detail=False):
    h=np.ascontiguousarray(history,dtype=float)
    x=np.ascontiguousarray(points,dtype=float)
    if x.ndim!=3 or x.shape[-1]!=2:
        raise ValueError("Expected xy sites per cell")
    n,m=x.shape[:2]
    if (h.shape!=(n,LAGS,13,3) or not n or (detail and m!=13)
        or not np.isfinite(h).all() or np.any(h[...,2]<0) or not np.isfinite(x).all()):
        raise ValueError("Invalid cell-specific ATP history or target geometry")
    values=np.zeros((n,m,3,2) if detail else (n,m,2))
    tab=table()
    rc=library().sample_autocrine(n,m,LAGS,tab.shape[2],DR,int(detail),h,x,tab,values)
    if rc:
        raise ValueError("Self-field outside distance table")
    return values


def hill(ca):
    return ca**4/(ca**4+HALF**4)


def split(d,soma_share):
    # Equal primary weights and a gradual contribution by short side branches.
    w=np.concatenate([np.ones_like(d),d/(d+2.)],axis=1)
    return np.column_stack((np.full(len(d),soma_share),(1.-soma_share)*w/w.sum(1,keepdims=True)))


class OwnField:
    def __init__(self,case,background,n,steps,rest,limit):
        self.gain,self.share=MODES[case]
        self.base=background
        self.limit=limit
        self.rest=rest
        self.history=np.zeros((n,LAGS,13,3))
        self.n=n
        self.h0=hill(rest)
        self.step=-1
        self.data=dict(flux=np.zeros((steps,n,13)),ca=np.zeros((steps,n)),
                       gate=np.zeros((steps+1,n)),pool=np.ones((steps+1,n)),
                       refill=np.zeros((steps,n)),sources=np.zeros((steps,n,13,3,2)),
                       background=np.zeros((steps,n,13,2)),limited=np.zeros(steps,dtype=int))
        self.normalize=1.-self.h0

    def begin(self,i,sites,d):
        """Hold the gate from the previous calcium update over this interval.
        Integrate store depletion and refill exactly before averaging the rate.
        """
        if self.step+1!=i or sites.shape!=(self.n,13,2) or d.shape!=(self.n,6):
            raise ValueError("Inconsistent release clock")
        self.step=i
        u=self.data
        r=u["gate"][i]
        q=u["pool"][i]
        k=1./REFILL+r*QMAX/POOL
        eq=1./(REFILL*k)
        mean=eq+(q-eq)*(-np.expm1(-k*DT)/(k*DT))
        u["pool"][i+1]=eq+(q-eq)*np.exp(-k*DT)
        u["refill"][i]=DT*(1.-mean)*self.gain*POOL/REFILL
        flow=self.gain*QMAX*r*mean
        u["flux"][i]=flow[:,None]*split(d,self.share)
        self.history[:,1:]=self.history[:,:-1].copy()
        self.history[:,0,:,:2]=sites
        self.history[:,0,:,2]=u["flux"][i]
        if self.gain:
            u["sources"][i]=sample(self.history,sites,True)
        u["background"][i]=np.stack(self.base(i,sites)[:2],axis=-1)

    def __call__(self,i,points):
        if i!=self.step:
            raise ValueError("Outside chemistry interval")
        a,b,n,t=self.base(i,points)
        if not self.gain:
            return a,b,n,t
        add=sample(self.history,points.reshape(self.n,-1,2)).reshape(a.shape+(2,))
        a=a+add[...,0]
        b=b+add[...,1]
        # Use the inherited upper ATP calibration limit at the clamped focal source.
        self.data["limited"][i]+=np.count_nonzero(a>self.limit)
        return np.minimum(a,self.limit),b,n,t

    def finish(self,i,ca):
        u=self.data
        u["ca"][i]=ca
        a=np.maximum(0.,hill(ca)-self.h0)/self.normalize
        u["gate"][i+1]=a+(u["gate"][i]-a)*np.exp(-DT/TAU) if self.gain else 0.


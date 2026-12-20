"""Finite receptor patches for the v0.7 projected movement rule.

The sampler sees local ligand values only. Center concentrations still feed
the Markov/PI3K and A2A/cAMP kinetics and the nondirectional gates.
"""
from dataclasses import dataclass
import numpy as np
from morpho import MorphoField


@dataclass(frozen=True)
class Patches:
    span: float = 5.            # µm between opposing samples
    samples: int | None = 2048  # effective independent trials per patch in 5 s
    floor: float = .01          # regularizes the empty fraction

    def __post_init__(self):
        if not (np.isfinite(self.span) and self.span > 0 and np.isfinite(self.floor)
                and 0 < self.floor <= 1):
            raise ValueError("Invalid patch spacing or regularizer")
        if self.samples is not None and (not isinstance(self.samples,int) or self.samples < 1):
            raise ValueError("Use positive integer samples or None for expected occupancy")


def directions(points):
    """Four offsets along and perpendicular to each shaft."""
    arms = points[:,1:] - points[:,:1]
    u = arms / np.maximum(np.linalg.norm(arms,axis=-1,keepdims=True),1e-12)
    v = np.stack((-u[...,1],u[...,0]),axis=-1)
    return np.stack((u,-u,v,-v),axis=-2)


def decode(ligand, kd, axes, cfg, rng, dt):
    """Bounded estimates of grad(log(Kd + ligand)) in inverse µm.

    The four occupancy fractions are conditional on availability. At saturation
    all samples can be bound, yielding no direction.
    """
    q = ligand / (kd + ligand)
    if cfg.samples is not None:
        n = max(1,round(cfg.samples*dt/5.))
        q = rng.binomial(n,q)/n
    plus,minus = q[...,::2],q[...,1::2]
    contrast = (plus-minus)/(1.-.5*(plus+minus)+cfg.floor)
    return (axes[...,::2,:]*contrast[...,None]).sum(axis=-2)/cfg.span


class PatchSensor:
    def __init__(self,mp,mo,seed,dt=5.,cfg=Patches()):
        self.cfg,self.dt,self.k = cfg,dt,mo.K
        self.kd,self.ka = 1.e6*mp.koff/mp.kon,mo.K_A2A
        self.rng = [np.random.default_rng([811,seed,i]) for i in (0,1)]
        if not (dt>0 and self.kd>0 and self.ka>0):
            raise ValueError("Invalid step or ligand scale")

    def sample(self,pts,w_atp,read):
        """read(xy) returns ATP, ADP, adenosine and TNF, never derivatives."""
        points = pts.reshape(-1,self.k+1,2)
        axes = directions(points)
        probes = points[:,1:,None,:] + (.5*self.cfg.span)*axes
        A,B,N,T = read(pts)
        a,b,n,_ = read(probes.reshape(-1,2))
        shape = probes.shape[:-1]
        signal = (b+w_atp*a).reshape(shape)
        p = decode(signal,self.kd,axes,self.cfg,self.rng[0],self.dt)
        # Restore the concentration units of the existing contrast gate.
        # The scalar center scale cannot provide direction.
        g = np.zeros_like(points)
        g[:,1:] = p*(self.kd+(B+w_atp*A).reshape(points.shape[:2])[:,1:,None])
        z = np.zeros_like(points)
        if np.any(n):
            z[:,1:] = decode(n.reshape(shape),self.ka,axes,self.cfg,self.rng[1],self.dt)
        return dict(A=A,B=B,N=N,T=T,gx=g[...,0].ravel(),gy=g[...,1].ravel(),
                    nx=z[...,0].ravel(),ny=z[...,1].ravel())


class ReceptorField(MorphoField):
    """Coupled wall solver. Only the sampling interface changes."""
    def __init__(self,tp,sensor):
        super().__init__(tp)
        self.sensor = sensor

    def concentrations(self,pts):
        i,j,w = self.weights(pts)
        return tuple((field[i,j]*w).sum(1) for field in (self.A,self.B,self.N,self.T))

    def sample_all(self,pts,w_atp):
        return self.sensor.sample(pts,w_atp,self.concentrations)

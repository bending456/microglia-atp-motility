"""Spherical ATP source with consecutive, saturable ATP and ADP hydrolysis.

Field times in seconds, lengths in µm, concentrations in µM. The radial
slice passes through the source. Shell amounts omit a common 4*pi factor.
"""
from dataclasses import dataclass
from functools import lru_cache
import csv
import numpy as np
from scipy.linalg import solve_banded
from run_receptor import ROOT, PointField, focal

OUT = ROOT/"results/turnover"
TISSUE = focal.TISSUE
D = TISSUE.D_free/TISSUE.tortuosity**2
# Rate multiplier for both conversion capacities, source concentration multiplier.
FIELDS = {"bulk": (1.,1.), "low_enzyme": (.1,1.), "dilute": (1.,.1)}


def save(name,rows):
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/name).open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


@dataclass(frozen=True)
class Profile:
    radii: np.ndarray
    atp: np.ndarray
    adp: np.ndarray
    budget: dict

    def sample(self,step,r):
        if step<0 or step>=len(self.atp):
            raise IndexError("outside the simulated time interval")
        # Inverse radius exactly interpolates the source-only steady solution.
        x = -1./np.maximum(1.,r)
        grid = -1./self.radii
        return (np.interp(x,grid,self.atp[step]),np.interp(x,grid,self.adp[step]))


def solve(source,enzyme=1.,dr=1.,dt=.25,outer=401.,seconds=1800,*,capacities=None):
    """Conservative shell fluxes with implicit diffusion and saturable conversion.

    Rows 0..359 contain 5 s mean fields for signaling and row 360 the final
    instantaneous field. ATP is clamped at 1 µm and ADP has zero inner flux.
    """
    if (not np.isfinite([source,enzyme,dr,dt,outer,seconds]).all() or
        source<0 or enzyme<0 or min(dr,dt,seconds)<=0 or outer<=1. or
        not np.isclose(round(5/dt)*dt,5.) or seconds%5 or
        not np.isclose(round((outer-1.)/dr)*dr,outer-1.)):
        raise ValueError("invalid radial field or sampling grid")
    va,vb = (TISSUE.Vbg_atp,TISSUE.Vbg_adp) if capacities is None else capacities
    if not np.isfinite([va,vb]).all() or min(va,vb)<0:
        raise ValueError("invalid reaction capacities")
    n = round((outer-1.)/dr)
    if n<2:
        raise ValueError("need at least two shells")
    edges = np.linspace(1.,outer,n+1)
    volume = np.diff(edges**3)/3.
    r = np.r_[1.,(edges[1:]+edges[:-1])/2.,outer]
    # Integrate the radial diffusion resistance across each interface.
    g = D*r[:-1]*r[1:]/np.diff(r)
    left,right = dt*g[:-1]/volume,dt*g[1:]/volume
    diag_a = 1.+left+right
    diag_b = diag_a.copy()
    diag_b[0] -= left[0]
    mat = np.zeros((3,n))
    mat[0,1:] = -right[:-1]
    mat[2,:-1] = -left[1:]
    a,b = np.zeros(n),np.zeros(n)
    stride = round(5./dt)
    atp = np.zeros((int(seconds/5)+1,n+2))
    adp = np.zeros_like(atp)
    atp[:,0] = source
    entered = exited = removed = produced = 0.
    worst = 0.
    for k in range(len(atp)-1):
        for _ in range(stride):
            rhs = a.copy()
            rhs[0] += left[0]*source
            # Refresh denominators within the steep onset. The very first
            # ATP influx must not see a linear clearance at arbitrarily high dose.
            for _it in range(4 if k<12 else 1):
                u = enzyme*va/(TISSUE.Km_atp+a)
                mat[1] = diag_a+dt*u
                a = solve_banded((1,1),mat,rhs,check_finite=False)
            converted = dt*u*a
            rhs = b+converted
            for _it in range(4 if k<12 else 1):
                v = enzyme*vb/(TISSUE.Km_adp+b)
                mat[1] = diag_b+dt*v
                b = solve_banded((1,1),mat,rhs,check_finite=False)
            entered += dt*g[0]*(source-a[0])
            exited += dt*g[-1]*(a[-1]+b[-1])
            removed += volume@(dt*v*b)
            produced += volume@converted
            err = abs(entered-exited-removed-volume@(a+b))/max(entered,1.)
            worst = max(worst,err)
            atp[k,1:-1] += a/stride
            adp[k,1:-1] += b/stride
    atp[-1,1:-1],adp[-1,1:-1] = a,b
    adp[:,0] = adp[:,1]
    if (not np.isfinite(atp+adp).all() or min(atp.min(),adp.min())<0 or
        atp.max()>source+1.e-9 or worst>1.e-8):
        raise ArithmeticError("field failed positivity or mass balance")
    budget = dict(input=entered,outer_loss=exited,downstream=removed,
                  ATP_stored=volume@a,ADP_stored=volume@b,ATP_to_ADP=produced,max_rel_error=worst)
    return Profile(r,atp,adp,budget)


@lru_cache(None)
def profile(dose,mode):
    enzyme,strength = FIELDS[mode]
    return solve(dose*strength,enzyme)


class Radial:
    """One call per solver step. The imposed bath is independent of moving cells."""
    def __init__(self,sensor,dose,mode,*,solution=None):
        self.profile = profile(dose,mode) if solution is None else solution
        self.sensor = sensor
        self.obst = []
        self.index = 0
        self.x,self.y = (np.arange(0,L+TISSUE.dx,TISSUE.dx) for L in (TISSUE.Lx,TISSUE.Ly))
        self.grid = np.stack(np.meshgrid(self.x,self.y,indexing='ij'),axis=-1)
        self.T = self.N = np.zeros(self.grid.shape[:-1])
        self.D = np.full_like(self.N,D)

    @property
    def A(self):
        return self.concentrations(self.grid,max(self.index-1,0))[0]

    @property
    def B(self):
        return self.concentrations(self.grid,max(self.index-1,0))[1]

    def concentrations(self,pts,step=None):
        r = np.linalg.norm(pts-focal.CENTER,axis=-1)
        a,b = self.profile.sample(self.index if step is None else step,r)
        return a,b,np.zeros_like(a),np.zeros_like(a)

    def sample_all(self,pts,w_atp):
        smp = self.sensor.sample(pts,w_atp,self.concentrations)
        self.index += 1
        return smp

    def step(self,*args):
        pass


def make_field(sensor,dose,mode):
    return PointField(sensor,dose,.30) if mode=="fixed" else Radial(sensor,dose,mode)


def audit():
    samples,budgets = [],[]
    for dose in (100,1000,3000,10000):
        for mode,(enzyme,strength) in FIELDS.items():
            coarse = profile(dose,mode)
            fine = solve(dose*strength,enzyme,dr=.5,dt=.125)
            far = solve(dose*strength,enzyme,outer=801.)
            rr = np.arange(2.,121.)
            def compare(ref):
                # Fractions of the largest target-region concentration for each species.
                return [max(np.abs(coarse.sample(i,rr)[k]-ref.sample(i,rr)[k]).max()
                            for i in range(len(ref.atp)))/ref.sample(-1+len(ref.atp),rr)[k].max()
                        for k in (0,1)]
            af,bf = compare(fine)
            ad,bd = compare(far)
            budgets.append(dict(dose=dose,mode=mode,**coarse.budget,
                                refined_atp=af,refined_adp=bf,domain_atp=ad,domain_adp=bd))
            for step in (0,2,6,12,60,240,360):
                for r in (2,5,10,25,40,60,80,120):
                    a,b = coarse.sample(step,r)
                    samples.append(dict(dose=dose,mode=mode,start_s=5*step,radius=r,ATP=a,
                                        ADP=b,ratio=b/a,agonist=b+.01*a))
    save("fields.csv",samples)
    save("mass.csv",budgets)


if __name__=="__main__":
    audit()

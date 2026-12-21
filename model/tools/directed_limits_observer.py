"""Observe the same path twice per cohort, with fixed movie or arrival endpoints."""
import numpy as np
from kinematics_observer import weights, safe


def observe(tips,year,stop,cap,pre=None,mask=None):
    """Use elapsed time including pauses and equal weighting within each sampling unit."""
    if year not in (2019,2024) or tips.shape!=(361,8,6,2):
        raise ValueError("invalid protocol or tip array")
    stride,limit = (6,240) if year==2019 else (4,360)
    pos = tips[:limit+1:stride]
    r = np.linalg.norm(pos,axis=-1)
    hit = r<=2.
    n = np.full((8,6),len(pos)-1)
    if stop:
        n = np.where(hit.any(0),hit.argmax(0),n)
    at = (n,*np.indices(n.shape))
    progress = r[0]-r[at]
    eligible = (r[0]>2.) & (n>0) & (progress>0.)
    w,e = weights(eligible,year)
    elapsed = np.maximum(1,n)*stride/12.
    delta = np.diff(pos,axis=0)
    size = np.linalg.norm(delta,axis=-1)
    valid = np.arange(len(size))[:,None,None]<n
    distance = (size*valid).sum(0)
    speed = distance/elapsed
    inward = progress/elapsed
    efficiency = progress/np.maximum(distance,1.e-12)
    direct = np.linalg.norm(pos[at]-pos[0],axis=-1)/np.maximum(distance,1.e-12)
    def avg(x):
        return safe(np.sum(w*x),w.sum())
    def select(flag):
        a,b = weights(eligible & flag,year)
        return safe(np.sum(a*speed),a.sum()),b
    half,half_e = select(efficiency>=.5)
    quarter,quarter_e = select(efficiency>=.25)
    strong,strong_e = select(efficiency>=.75)
    # Same inward tracks at both endpoints, even if one endpoint expands eligibility.
    stop_at = np.where(hit.any(0),hit.argmax(0),len(pos)-1)
    same,same_e = select((r[0]>r[-1]) & (r[0]>r[(stop_at,*np.indices(n.shape))]))
    arrivals,arrivals_e = select(hit.any(0))
    # Ties at 0.5 count as slow.
    rates = size*12./stride
    active = (rates>.5)&valid
    fraction = avg(active.sum(0)/np.maximum(n,1))
    fast = avg((size*active).sum(0)/elapsed)
    slow = avg((size*(valid&~active)).sum(0)/elapsed)
    uv = delta/np.maximum(size[...,None],1.e-12)
    pairs = active[1:]&active[:-1]
    turns = (uv[1:]*uv[:-1]).sum(-1)
    counts = avg(pairs.sum(0)/np.maximum(1,n-1))
    total = avg((turns*pairs).sum(0)/np.maximum(1,n-1))
    path = avg(speed)
    if np.isfinite(path) and (abs(fast+slow-path)>1e-8 or path>cap+1e-8):
        raise AssertionError("invalid decomposition or cap breach")
    def over(v):
        return avg(((rates>v+1.e-8)&valid).sum(0)/np.maximum(n,1))
    def native(flag):
        use = np.arange(360)[:,None,None]<n*stride
        return avg((flag&use).sum(0)/np.maximum(1,n*stride))
    return dict(eligible=e,responders=int((w>0).sum()),path=path,radial=avg(inward),
                straight=avg(direct),efficiency=avg(efficiency),minutes=avg(elapsed),
                hit=avg(hit.any(0)),half_path=half,half_eligible=half_e,
                quarter_path=quarter,quarter_eligible=quarter_e,
                strong_path=strong,strong_eligible=strong_e,
                common_path=same,common_eligible=same_e,
                arrival_path=arrivals,arrival_eligible=arrivals_e,
                slow=1.-fraction,active_part=fast,slow_part=slow,
                active_speed=safe(fast,fraction),cos_part=total,pairs=counts,cosine=safe(total,counts),
                over6=over(6.),over8=over(8.),over10=over(10.),near_cap=over(.99*cap),
                requested=native(pre>cap) if pre is not None else np.nan,
                disabled=native(~mask) if mask is not None else np.nan)

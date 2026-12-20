"""Kinematic readouts from saved CA1 tip tracks under matched movie protocols."""
import numpy as np
from exposure_observer import PIXEL, observe

YEARS = (2019,2024)


def weights(keep,year):
    """Unit weight per preparation, equal cells (2024), then equal responders."""
    if year==2019:
        n = keep.sum()
        return (keep/n if n>=3 else np.zeros_like(keep,float)),float(n>=3)
    if year!=2024:
        raise ValueError("unknown protocol")
    counts = keep.sum(axis=1,keepdims=True)
    good = counts>=3
    w = keep*good/np.maximum(counts,1)/max(1,good.sum())
    return w,float(good.mean())


def safe(x,y):
    return x/y if y>0 else np.nan


def kinematics(tips,year,group,flags=None,*,stop=False):
    """One group. Track durations stop only at movie end or sampled arrival."""
    dt,limit = {2019:(30,1200),2024:(20,1800)}[year]
    stride = dt//5
    p = tips[:limit//5+1:stride]
    r = np.linalg.norm(p,axis=-1)
    hit = r<=2.
    n = np.full(r.shape[1:],len(p)-1)
    if year==2024 or stop:
        n = np.where(hit.any(axis=0),hit.argmax(axis=0),n)
    end = np.indices(n.shape)
    last = (n,*end)
    radial = r[0]-r[last]
    valid = np.arange(len(p)-1)[:,None,None]<n
    elapsed = np.maximum(n,1)*dt/60.
    v = np.diff(p,axis=0)
    length = np.linalg.norm(v,axis=-1)
    distance = (length*valid).sum(axis=0)
    direct = np.linalg.norm(p[last]-p[0],axis=-1)
    efficiency = radial/np.maximum(distance,1.e-15)
    responding = (r[0]>2.) & (radial>0.) & (n>0)
    w,elig = weights(responding,year)
    speed = distance/elapsed
    def avg(x):
        return safe((w*x).sum(),w.sum())
    def subset(threshold):
        a,e = weights(responding & (efficiency>=threshold),year)
        return safe((a*speed).sum(),a.sum()),e
    reference = observe(tips,year,"stop" if stop else "primary",group)
    np.testing.assert_allclose([avg(speed),avg(radial/elapsed),elig],
                               [reference["path"],reference["radial"],reference["eligible"]],atol=1e-10)
    latent = np.nan
    if flags is not None:
        if flags.shape!=(360,8,6) or flags.dtype!=bool:
            raise ValueError("invalid motor masks")
        delta = np.linalg.norm(np.diff(tips,axis=0),axis=-1)
        if np.any(delta[~flags]>1.e-8):
            raise ValueError("paused arm moved")
        span = np.arange(360)[:,None,None]<n*stride
        latent = avg((span & ~flags).sum(0)/np.maximum(n*stride,1))
    half,ehalf = subset(.5)
    out = dict(**reference,straightness=avg(direct/np.maximum(distance,1.e-15)),
               efficiency=avg(efficiency),path_half=half,eligible_half=ehalf,
               fraction_half=avg(efficiency>=.5),disabled=latent,
               over6=avg(((length>6.*dt/60.) & valid).sum(0)/np.maximum(n,1)),
               over10=avg(((length>10.*dt/60.) & valid).sum(0)/np.maximum(n,1)))
    unit = v/np.maximum(length[...,None],1.e-15)
    cos = (unit[1:]*unit[:-1]).sum(axis=-1)
    for threshold in (.25,.5,1.,PIXEL*60./dt):
        active = (length>threshold*dt/60.) & valid
        pairs = active[1:] & active[:-1]
        a = avg(active.sum(0)/np.maximum(n,1))
        fast = avg((length*active).sum(0)/elapsed)
        slow = avg((length*(valid & ~active)).sum(0)/elapsed)
        adjacent = avg(pairs.sum(0)/np.maximum(n-1,1))
        turn = avg((cos*pairs).sum(0)/np.maximum(n-1,1))
        np.testing.assert_allclose(fast+slow,out["path"],atol=1e-10)
        yield dict(**out,threshold=threshold,pause=1.-a,active_speed=safe(fast,a),
                   slow_speed=safe(slow,1.-a),active_part=fast,slow_part=slow,
                   cosine=safe(turn,adjacent),pairs=adjacent,turn_part=turn)

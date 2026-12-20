"""Re-observe identical physical paths using either CA1 tracking protocol."""
from itertools import product
import argparse
import numpy as np
from exposure_focal import GROUPS, filename, design
from exposure_field import OUT,save

PIXEL = 284./1024.
YEARS = (2019,2024)
SCENARIOS = ("primary","stop","pixel","jitter","onset")


def tracks(tips,year,scenario,group):
    """One row per tip that starts outside the source.

    Arrival is the first sampled radius <=2 µm. Jitter and quantization
    perturb the measurements, never the trajectory or contact score.
    """
    dt,limit = {2019:(30,1200),2024:(20,1800)}[year]
    t = np.arange(0,limit+dt,dt)
    p = tips[t//5]
    if scenario in ("pixel","jitter"):
        rng = np.random.default_rng([1281,year,group])
        if scenario=="jitter":
            p = p+rng.normal(0.,PIXEL/2.,size=p.shape)
        # Snap to the same lattice for every frame and the pipette centre.
        phase = rng.uniform(-.5,.5,size=2)
        p = np.rint(p/PIXEL+phase)*PIXEL
    elif scenario not in SCENARIOS:
        raise ValueError("unknown tracking convention")
    r = np.linalg.norm(p,axis=-1)
    hit = r<=2.
    last = np.full(r.shape[1:],len(t)-1)
    if year==2024 or scenario=="stop":
        last = np.where(hit.any(0),hit.argmax(0),last)
    first = np.zeros_like(last)
    if scenario=="onset":
        # Anchor at the frame before the first net advance of at least 1 µm,
        # with no threshold on subsequent velocities.
        advance = (r[0]-r>=1.) & (np.arange(len(t))[:,None,None]<=last)
        first = np.where(advance.any(0),advance.argmax(0)-1,last)
    cell,arm = np.where((r[0]>2.)&(last>first))
    start,end = first[cell,arm],last[cell,arm]
    elapsed = (end-start)*dt/60.
    lengths = np.linalg.norm(np.diff(p,axis=0),axis=-1)
    integral = np.zeros_like(r)
    np.cumsum(lengths,axis=0,out=integral[1:])
    length = integral[end,cell,arm]-integral[start,cell,arm]
    progress = r[start,cell,arm]-r[end,cell,arm]
    return cell,length/elapsed,progress/elapsed,elapsed,hit.any(0)[cell,arm]


def observe(tips,year,scenario,group):
    cell,path,radial,duration,hit = tracks(tips,year,scenario,group)
    rows = []
    maximum = 8 if year==2019 else 5
    # Conditional expectation over random subsampling without replacement.
    # Both extreme subsets of any allowed size are attained at the minimum size 3.
    for i in (range(8) if year==2024 else [None]):
        keep = radial>0.
        if i is not None:
            keep &= cell==i
        x = path[keep]
        n = len(x)
        if n<3:
            continue
        m = min(maximum,n)
        counts = np.arange(3,m+1)
        var = x.var(ddof=1)*np.mean(1./counts-1./n)
        v = radial[keep]
        rows.append([x.mean(),v.mean(),duration[keep].mean(),hit[keep].mean(),n,
                     np.sort(x)[:3].mean(),np.sort(x)[-3:].mean(),var,
                     x[np.argsort(v)[-3:]].mean()])
    columns = ("path","radial","minutes","hit","responders","lower","upper","subsample_sd","directed")
    if not rows:
        return dict(eligible=0.,**dict.fromkeys(columns,np.nan))
    avg = np.mean(rows,axis=0)
    avg[7] = np.sqrt(max(0.,avg[7])/len(rows))
    return dict(eligible=len(rows)/(8 if year==2024 else 1),**dict(zip(columns,avg,strict=True)))

def analyze(group):
    rows = []
    with np.load(filename(group),allow_pickle=False) as z:
        if int(z["group"])!=group:
            raise ValueError("incorrect track identity")
        for dose,scale,motion,rs in design():
            if dose<1000:
                continue
            tips = z[f"t{dose}_{scale}_{motion}"]
            if tips.shape!=(361,8,6,2) or not np.isfinite(tips).all():
                raise ValueError("invalid trajectories")
            for year,scenario in product(YEARS,SCENARIOS):
                rows.append(dict(group=group,scale=scale,motion=motion,dose=dose,year=year,
                                 scenario=scenario,**observe(tips,year,scenario,group)))
    save(f"observed_{group}.csv",rows)
    print(group,len(rows),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups",type=int,nargs="+",default=GROUPS)
    for g in p.parse_args().groups:
        analyze(g)

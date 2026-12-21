"""Post hoc outcomes. Movement and leadership use the original six primaries.
Contact is assessed among all actually present endpoints, including daughters.
"""
import numpy as np
from ramified_geometry import endpoints
from membrane_compare_score import evaluate as primary_score

CELL_COUNTS=("leaders","hit30","hit60","lost","branch_first","branch_tie",
             "primary_hit30","primary_hit60","family_leaders","ever_branched",
             "ever_2um","at60","lost_after30","hit10")
COUNTS=CELL_COUNTS+("births","pruned","joint60")


def evaluate(data,groups):
    n=len(groups)
    tips,soma=data["tips"],data["soma"]
    old=primary_score(tips,soma,groups)
    out={k:old[k] for k in ("leaders","early","v2024_arrival","v2019_arrival","n2024_arrival")}
    out.update(primary_hit30=old["hit30"],primary_hit60=old["hit60"])
    d=data["length"] if "length" in data else np.zeros(tips.shape[:-1])
    a=data["angle"] if "angle" in data else np.zeros_like(d)
    assert np.isfinite(d).all() and (d>=0.).all() and not d[0].any()
    present=d>0.
    _,end=endpoints(tips-soma[:,None],d,a)
    daughter=np.where(present,np.linalg.norm(soma[:,None]+end,axis=-1),np.inf).min(2)
    primary=np.linalg.norm(tips,axis=-1).min(2)
    nearest=np.minimum(primary,daughter).reshape(721,n,8)
    hit=nearest<=2.
    cum=np.logical_or.accumulate(hit,axis=0)
    t=np.where(cum[-1],hit.argmax(0)/12.,60.)
    def first(dist):
        h=dist<=2.
        return np.where(h.any(0),h.argmax(0),721)
    def count(x):
        return x.reshape(n,8).sum(1)
    def events(x):
        return count(x.sum((0,2)))
    def mean(x):
        return x.reshape(n,8).mean(1)
    ft,fd=first(primary),first(daughter)
    out.update(branch_first=count(fd<ft),branch_tie=count((fd==ft)&(fd<721)),
        hit10=cum[120].sum(1),hit30=cum[360].sum(1),hit60=cum[-1].sum(1),
        at60=hit[-1].sum(1),joint60=hit.all(2).any(0).astype(int),
        lost=(cum&~hit).any(0).sum(1),lost_after30=(cum[361:]&~hit[361:]).any(0).sum(1),
        advance=(nearest[0]-nearest[120]).mean(1),rmst60=t.mean(1),
        births=events(present[1:]&~present[:-1]),pruned=events(present[:-1]&~present[1:]),
        tips10=6.+mean(present[120].sum(1)),tips60=6.+mean(present[-1].sum(1)),
        tips60_2um=6.+mean((d[-1]>=2.).sum(1)),ever_branched=count(present.any((0,2))),
        ever_2um=count((d>=2.).any((0,2))),child_um60=mean(d[-1].sum(1)),
        time_avg_tips=6.+mean(present[1:].sum(2).mean(0)))
    # Sensitivity to scoring the total arbor supported by each primary.
    length=np.linalg.norm(tips[:121]-soma[:,None],axis=-1)+d[:121]
    gain=length[96:]-length[0]
    top=np.sort(gain,axis=2)
    leads=(gain>=5.-1.e-8)&(gain-top[:,:,[-2]]>=2.-1.e-8)
    out["family_leaders"]=count(leads.all(0).any(1))
    np.testing.assert_allclose(out["births"]-out["pruned"],8.*(out["tips60"]-6.))
    return out

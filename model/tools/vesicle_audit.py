"""Check full-precision vesicle runs in memory before any archive reduction."""
import numpy as np

from armca_audit import inputs
from autocrine_audit import switches
from clear_audit_kernel import compiled, KINDS
from membrane_compare_verify import starts
from p2feedback_verify import start
from ramified_audit import daughters
import priority60 as p

TOL = 1.e-7


def _validate(d,n,check):
    shapes = dict(soma=(n,2), tips=(721,n,6,2), caps=(n,6), expr=(n,), mass_error=(),
                  enabled=(720,n,6), flux=(720,n,13), ca=(720,n), local_ca=(720,n,12),
                  site_gate=(721,n,13), gate=(721,n), refill=(720,n), pool=(721,n),
                  sources=(720,n,13,3,2), background=(720,n,13,2), limited=(720,),
                  somatic=(721,n), reserve=(721,n), docked=(721,n,12),
                  recruitment=(720,n,12))
    for k in ("length","angle","shrinking","daughter_enabled"):
        shapes[k] = (721,n,6)
    for k in ("branch_target","anchor","occ","pip","surface12"):
        shapes[k] = (720,n,6 if k in ("branch_target","anchor") else 13)
    for k,shape in shapes.items():
        check(k in d and np.shape(d[k])==shape and np.isfinite(d[k]).all(),k+" shape or value")
    for k in ("enabled","shrinking","daughter_enabled"):
        check(d[k].dtype==bool,k+" type")
    check(0.<=float(d["mass_error"])<1.e-8,"receptor mass")


def _geometry(d,groups,radius,check):
    soma,tips,caps = (d[k] for k in ("soma","tips","caps"))
    cfg = p.setting("pause11","off")
    check(not cfg.motor.motor.priority and not cfg.motor.motor.requested and
          cfg.kind=="none" and cfg.motor.gain==0., "priority or requested arm")
    check(np.array_equal(d["expr"],starts(groups)[0]), "expression")
    expected = np.vstack([p.f.limits(70000+g,cfg.motor,8) for g in groups])
    check(np.array_equal(caps,expected), "speed caps")
    offset = tips-soma[:,None]
    ell = np.linalg.norm(offset,axis=-1)
    total = (ell+d["length"]).sum(-1).max()
    check(ell.min()>=5.-TOL and ell.max()<=60.+TOL and total<=240.+TOL, "tree budget")
    speed = np.linalg.norm(np.diff(tips,axis=0),axis=-1)*12.
    excess = np.max(speed-caps,initial=0.)
    paused = speed[~d["enabled"]].max(initial=0.)
    check(max(excess,paused)<=TOL,"primary speed and pauses")
    shortest = np.inf
    with compiled() as audit_path:
        for j,g in enumerate(groups):
            s = slice(8*j,8*j+8)
            start_soma,start_tips = start(g,radius)
            check(np.array_equal(soma[s],start_soma) and
                  np.allclose(tips[0,s],start_tips,atol=1.e-10,rtol=0.),"initial geometry")
            result = audit_path(soma[s],tips[:,s])
            check(all(result[k+"_intervals"]==0 for k in KINDS),"primary sweep")
            shortest = min(shortest,result["shortest_um"])
    row = dict(mass_error=float(d["mass_error"]), peak_total=float(total),
               shortest_um=shortest, primary_excess=float(excess), paused_speed=float(paused))
    row.update(daughters(d,offset,check))
    check(row["peak_path"]<=60.+TOL,"daughter path length")
    return offset,ell,row


def _balance(d,check):
    pool,flow,refill = (d[k] for k in ("pool","flux","refill"))
    soma,reserve,docked = (d[k] for k in ("somatic","reserve","docked"))
    check(min(x.min() for x in (soma,reserve,docked,pool,flow,refill))>=-1.e-12,
          "negative release or compartment")
    tips = reserve+docked.sum(-1)
    check(max(soma.max(),tips.max())<=.5+1.e-12 and pool.max()<=1.+1.e-12,
          "compartment capacity")
    check(abs(pool[0]-1.).max()<1.e-12,"initial store")
    err = abs(soma+tips-pool).max()
    residual = abs(150000.*np.diff(pool,axis=0)+5.*flow.sum(-1)-refill).max()
    check(err<1.e-12 and residual<1.e-8,"release and store accounting")
    check(not flow[:,:,7:][d["length"][:-1]==0.].any(),"absent daughter emitted ATP")
    return dict(pool_mass_error=float(residual), compartment_error=float(err),
                min_pool=float(pool.min()), peak_rate=float(flow.sum(-1).max()))


def _gates(d,case,check):
    ca,local,site = (d[k] for k in ("ca","local_ca","site_gate"))
    live = d["length"][:-1]>0.
    check(ca.min()>0. and local[:,:,:6].min()>0. and (local[:,:,6:][live]>0.).all()
          and not local[:,:,6:][~live].any(), "calcium topology")
    check(not site[0].any() and site.min()>=0. and site.max()<=1.+1.e-12,"release gates")
    c = np.concatenate((ca[...,None],local),axis=-1)
    baseline = 1./(1.+(.2/.08)**4)
    act = np.where(c>.08+1.e-12,(c**4/(c**4+.2**4)-baseline)/(1.-baseline),0.)
    expected = site[:-1]+(1.-np.exp(-.25))*(act-site[:-1])
    expected[...,7:] *= live
    error = abs(site[1:]-expected).max()
    check(error<1.e-12,"site gate replay")
    # The archived gate is a capacity-weighted diagnostic, independent of
    # the actual distribution of the reserve or the recruitment weights.
    lengths = d["length"]
    w = lengths/(lengths+2.)
    tip = (site[:,:,1:7].sum(-1)+(w*site[:,:,7:]).sum(-1))/(6.+w.sum(-1))
    check(abs(.5*(site[:,:,0]+tip)-d["gate"]).max()<1.e-12,"gate diagnostic")
    if case=="silent":
        check(not d["flux"].any() and not d["sources"].any() and
              abs(d["pool"]-1.).max()<1.e-12 and abs(c[c>0.]-.08).max()<1.e-12,
              "resting release")
    else:
        check(d["flux"].sum((0,2)).min()>0.,"missing release")
    return dict(gate_error=float(error),peak_ca=float(ca.max()),peak_local=float(local.max()))


def _exchange(reserve,x,w,tau):
    # Total tip content stays fixed. The reserve-docked difference decays
    # twice as fast as each deviation from the current target distribution.
    total = x.sum(-1)
    moved = .5*(reserve-total)*(-np.expm1(-5./tau))
    deviation = x-w*total[...,None]
    return reserve-moved, w*(total+moved)[...,None]+np.exp(-2.5/tau)*deviation


def _replay(d,case,check):
    tau = {"fast":15.,"slow":180.}.get(case,60.)
    beta = {"neutral":0.,"strong":16.}.get(case,4.)
    soma,reserve,x,w = (d[k] for k in ("somatic","reserve","docked","recruitment"))
    check(abs(soma[0]-.5).max()<1.e-12 and abs(reserve[0]-.25).max()<1.e-12 and
          abs(x[0,:,:6]-.25/6.).max()<1.e-12 and not x[0,:,6:].any(),"initial distribution")
    check(w.min()>=0. and abs(w.sum(-1)-1.).max()<1.e-12,"recruitment weights")
    refill_fraction = -np.expm1(-2.5/600.)
    weights_err = state_err = release_err = refill_err = returned = 0.
    for i in range(720):
        lengths = d["length"][i]
        weights = np.concatenate((np.ones_like(lengths),lengths/(lengths+2.)),axis=1)
        if i and beta:
            occ,pip = d["occ"][i-1],d["pip"][i-1,:,1:]
            s = np.maximum(0.,occ[:,1:]-occ[:,:1])*pip/(pip+.1)
            weights *= 1.+beta*s*s/(s*s+.02**2)
        weights /= weights.sum(1,keepdims=True)
        weights_err = max(weights_err,abs(weights-w[i]).max())
        # A disappearing daughter retains its pre-motion inventory until
        # this step, when the reserve recovers it before either half step.
        dock = x[i].copy()
        recycle = np.where(lengths==0.,dock[:,6:],0.)
        dock[:,6:] -= recycle
        returned += recycle.sum()
        r = reserve[i]+recycle.sum(1)
        h = soma[i]
        added_s = (.5-h)*refill_fraction
        added_r = (.5-r-dock.sum(-1))*refill_fraction
        r,dock = _exchange(r+added_r,dock,weights,tau)
        stores = np.column_stack((h+added_s,dock))
        emitted = stores*(-np.expm1(-d["site_gate"][i]*5./6.))
        release_err = max(release_err,abs(30000.*emitted-d["flux"][i]).max())
        post = stores-emitted
        h = post[:,0]
        r,dock = _exchange(r,post[:,1:],weights,tau)
        late_s = (.5-h)*refill_fraction
        late_r = (.5-r-dock.sum(-1))*refill_fraction
        refill = (added_s+added_r+late_s+late_r)*150000.
        refill_err = max(refill_err,abs(refill-d["refill"][i]).max())
        state_err = max(state_err,abs(h+late_s-soma[i+1]).max(),
                        abs(r+late_r-reserve[i+1]).max(),abs(dock-x[i+1]).max())
    check(max(weights_err,state_err)<1.e-12 and max(release_err,refill_err)<1.e-8,
          "recruitment, docking, release or refill replay")
    return dict(recruitment_error=float(weights_err), store_error=float(state_err),
                release_error=float(release_err), refill_error=float(refill_err),
                returned_um_um3=float(150000.*returned))


def audit(d,job):
    """Return numerical diagnostics for one full in-memory 60-minute trajectory."""
    stage,case,dose,radius,groups = job
    if case in ("arm","original_on"):
        return {}
    groups = tuple(groups)
    def check(ok,reason):
        if not ok:
            raise ValueError(f"{stage} {case} {dose} {radius} {groups[0]} failed {reason}")
    check(case in {"vesicle","neutral","fast","slow","strong","silent"},"case")
    check((dose==0)==(case=="silent"),"zero exposure")
    _validate(d,8*len(groups),check)
    row = _balance(d,check)
    row.update(_gates(d,case,check))
    row.update(_replay(d,case,check))
    offset,ell,metrics = _geometry(d,groups,radius,check)
    row.update(metrics)
    # The fast and slow conditions vary docking time. All chemical replays
    # use the unchanged arm calcium coupling time of five seconds.
    a,stats = inputs(d,"arm",dose,offset,ell,check)
    row.update(stats)
    row.update(switches(d,groups,a,check))
    return {k:v.item() if isinstance(v,np.generic) else v for k,v in row.items()}

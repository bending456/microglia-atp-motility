"""Audit arm calcium trajectories, release, geometry and reference conditions.

Run from model/ with python -B tools/armca_audit.py. --wait SECONDS allows
a batch to finish while completed files are checked. Archive checks use
one job at a time. Receptor and local calcium replay uses a permutation of
the six families on one cell per group for 24 intervals.
"""
import argparse
import csv
import json
import os
from time import monotonic, sleep
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

import armca as model
import autocrine_audit as legacy
import autocrine_field as af
from armca_colab import FILES
from clear_audit_kernel import compiled, KINDS
from membrane_compare_verify import ROOT, field, opened, permission, starts
from p2feedback_verify import start
from ramified_audit import daughters, digest
from ramified_score import evaluate

OUT = model.OUT
TOL = 1.e-7
TAU = {"arm":5., "fast":1., "slow":20., "silent":5., "pooled":5.}
PAIRED = {"paired":"primary", "freshpairs":"replication", "lowpairs":"dose"}
ORDER = np.array([2,5,3,0,1,4])
SLOTS = np.r_[0,ORDER+1,ORDER+7]


def release(x,case,check):
    if case not in TAU:
        return legacy.release(x,case,check)
    ca,local,site,r,q,flow,refill = (x[k] for k in
        ("ca","local_ca","site_gate","gate","pool","flux","refill"))
    d = x["length"]
    alive = d[:-1]>0.
    check(ca.min()>0. and local[:,:,:6].min()>0. and (local[:,:,6:][alive]>0.).all()
          and not local[:,:,6:][~alive].any(), "calcium and presence")
    check(min(site.min(),q.min(),r.min(),flow.min(),refill.min())>=0. and
          max(site.max(),q.max(),r.max())<=1.+1.e-12, "gate, pool, release range")
    check(not site[0].any() and not flow[0].any() and (q[0]==1.).all(), "initial state")
    c = np.concatenate((ca[...,None],local),axis=-1)
    rest = 1./(1.+(.2/.08)**4)
    act = np.where(c>.08+1.e-12,(c**4/(c**4+.2**4)-rest)/(1.-rest),0.)
    target = site[:-1]+(1.-np.exp(-.25))*(act-site[:-1])
    target[...,7:] *= alive
    gate_error = abs(target-site[1:]).max()
    check(gate_error<1.e-12, "local calcium release gates")
    weights = np.concatenate((np.ones_like(d),d/(d+2.)),axis=-1)
    weights /= weights.sum(-1,keepdims=True)
    tips = weights*site[:,:,1:]
    if case=="pooled":
        tips = weights*tips.sum(-1,keepdims=True)
    request = .5*np.concatenate((site[:,:,:1],tips),axis=-1)
    check(abs(request.sum(-1)-r).max()<1.e-12,"total gate")
    perm = model.demands(site[:,:,SLOTS].reshape(-1,13),d[:,:,ORDER].reshape(-1,6),
                         case=="pooled").reshape(request.shape)
    symmetry = abs(perm-request[:,:,SLOTS]).max()
    check(symmetry<1.e-12, "arm permutation")
    lam = 1./600.+r[:-1]/6.
    eq = 1./(600.*lam)
    mean = eq+(q[:-1]-eq)*(-np.expm1(-5.*lam))/(5.*lam)
    end = eq+(q[:-1]-eq)*np.exp(-5.*lam)
    check(abs(end-q[1:]).max()<1.e-12, "pool dynamics")
    check(abs(refill-(1.-mean)*1250.).max()<1.e-8, "pool refill")
    check(abs(flow-25000.*request[:-1]*mean[...,None]).max()<1.e-9, "local secretion")
    err = abs(5.*flow.sum(-1)+150000.*np.diff(q,axis=0)-refill).max()
    check(err<1.e-8, "release budget")
    check(not flow[:,:,7:][~alive].any(), "release from absent daughter")
    born = (d[1:]>0.) & (d[:-1]==0.)
    check(not site[1:,:,7:][born].any(), "new daughter inherited a gate")
    if case=="silent":
        check(not flow.any() and not x["sources"].any() and (q==1.).all() and
              abs(c[c>0.]-.08).max()<1.e-12, "zero-source control")
    else:
        check(flow.sum((0,2)).min()>0., "missing release")
    return dict(gate_error=gate_error, pool_mass_error=err, min_pool=q.min(), peak_ca=ca.max(),
                peak_local=local.max(), symmetry_error=symmetry, peak_rate=flow.sum(-1).max())


def inputs(x, case, dose, offset, ell, check):
    """Replay the 13 sites and bound or reconstruct every additional lookup."""
    n = len(x["soma"])
    soma = x["soma"][:,None]
    _, grid, ATP, ADP = field(dose)
    limit = 10000. if dose>1000 else 1000.
    history = np.zeros((n,8,13,3))
    frac = np.r_[.05:.9:.1,1.]
    side = np.array([1./6,.5,1.])
    # Replay 24 steps from one cell with the most daughter activity per preparation.
    count = (x["length"][:24]>0.).sum((0,2)).reshape(-1,8)
    idx = 8*np.arange(len(count))+count.argmax(axis=1)
    p = model.p.f
    mo = p.projected_params(w_rep=2.,allow_transitions=False,tnf_on=False,
                            ell_min=5.,tau_expr=np.inf)
    cls, kw = ((model.ArmSignal, dict(tau=TAU[case])) if case in TAU
               else (model.TreeMembrane, {}))
    state = cls(p.params("adapted"),mo,x["expr"][idx],ell[0,idx][:,ORDER],dose,**kw)
    ca_err = 0.
    check(abs(state.rest[28]-.08)<1.e-12, "resting calcium")
    src_err = bg_err = chem_err = independent = excess = peak_b = 0.
    cap = np.zeros(720,int)
    soma_atp = np.empty((720,n,1))
    check(x["sources"].min()>=0. and x["background"].min()>=0., "negative ligand")
    for t in range(720):
        d, angle = x["length"][t], x["angle"][t]
        u = offset[t]/ell[t,...,None]
        v = np.stack((-u[...,1],u[...,0]),axis=-1)
        base = soma+u*(1.25+.75*ell[t])[...,None]
        vec = d[...,None]*(np.cos(angle)[...,None]*u+np.sin(angle)[...,None]*v)
        sites = np.concatenate((soma,x["tips"][t],base+vec),axis=1)
        history[:,1:] = history[:,:-1].copy()
        history[:,0,:,:2] = sites
        history[:,0,:,2] = x["flux"][t]
        recorded = x["sources"][t]
        detail = af.sample(history,sites,detail=True)
        src_err = max(src_err, abs(recorded-detail).max())
        j = t%n
        independent = max(independent, abs(recorded[j]-legacy.own_reference(history[j],sites[j])).max())
        probes = sites[:,1:7,None]+2.5*np.stack((u,-u,v,-v),axis=2)
        radius = 5.+(ell[t]-5.)[...,None]*frac
        shafts = soma[:,:,None]+u[:,:,None]*radius[...,None]
        daughters = base[:,:,None]+vec[:,:,None]*side[:,None]
        # The six daughter endpoints are recorded but only sampled once as
        # the final daughter bins. Primary endpoints are sampled twice.
        pts = np.concatenate([sites,probes.reshape(n,24,2),shafts.reshape(n,60,2),
                              daughters.reshape(n,18,2)],axis=1)
        r = -1./np.maximum(1.,np.linalg.norm(pts,axis=-1))
        bg = np.stack((np.interp(r,grid,ATP[t]),np.interp(r,grid,ADP[t])),axis=-1)
        bg_err = max(bg_err,abs(bg[:,:13]-x["background"][t]).max())
        # Bound each cell's additional ATP and ADP by the response to the
        # same history with every previous emitter at distance zero.
        tab = af.table()
        bound = (history[:,:,:1,2,None]*tab[:,0,0][:,None]).sum((1,2))
        bound += (history[:,:,1:,2,None]*tab[:,1,0][:,None]).sum((1,2))
        possible = bg[:,:,0]+bound[:,None,0]>=limit-1.e-9
        if t<24:
            possible[idx] = True
        possible[:,:13] = False
        add = np.zeros_like(bg)
        add[:,:13] = detail.sum(2)
        cells,slots = np.nonzero(possible)
        if len(cells):
            add[cells,slots] = af.sample(history[cells],pts[cells,slots,None])[:,0]
        peak_b = max(peak_b,(bg[:,:,1].max(1)+bound[:,1]+.01*limit).max())
        src_err = max(src_err,abs(add[:,:13]-recorded.sum(2)).max())
        a,b = (bg+add).transpose(2,0,1)
        cap[t] = (a[:,:7]>limit).sum()+(a[:,13:]>limit).sum()
        excess = max(excess,a.max()-limit)
        a = np.minimum(a,limit)
        peak_b = max(peak_b,(b+.01*a).max())
        soma_atp[t] = a[:,:1]
        if t<24:
            def read(lo,hi):
                return tuple(z[idx,lo:hi].reshape(len(idx),6,-1)[:,ORDER] for z in (a,b))
            def sample(f):
                check(np.allclose(f,frac,rtol=0.,atol=1.e-12), "shaft fractions")
                return read(37,97)
            order = SLOTS[:7]
            state(ell[t,idx][:,ORDER],dict(A=a[idx][:,order],B=b[idx][:,order]),
                  sample,d[idx][:,ORDER],read(97,None))
            if case in TAU:
                ca_err = max(ca_err,abs(state.local_ca-x["local_ca"][t,idx][:,SLOTS[1:]-1]).max())
            for key in ("occ","pip","anchor","surface12","ca"):
                actual = state.y[:,28] if key=="ca" else getattr(state,key)
                ref = x[key][t,idx]
                if key!="ca":
                    ref = ref[:,ORDER if key=="anchor" else SLOTS]
                chem_err = max(chem_err,abs(actual-ref).max())
    check(src_err<1.e-9 and independent<1.e-9, "same-cell source decomposition")
    check(bg_err<1.e-7, "focal background")
    check(np.array_equal(cap,x["limited"]) and peak_b<=limit, "lookup limits")
    check(max(chem_err,ca_err)<1.e-8 and state.mass_error<1.e-8, "receptor and calcium prefix")
    return soma_atp, dict(source_error=src_err, isolate_error=independent, background_error=bg_err,
             limited_reads=cap.sum(), total_reads=109*n*720, replay_local=ca_err if case in TAU else None,
             cap_excess=excess, effective_adp_bound=peak_b, replay_error=chem_err,
             replay_mass=state.mass_error)


def compare_reference(x,job,check):
    stage,case,dose,radius,groups = job
    if case=="mixed" and stage in PAIRED:
        # Earlier quantile runs retained only per-preparation summaries.
        with (legacy.OUT/"matched_quantiles.csv").open(encoding="utf8") as stream:
            rows = {int(row["group"]):row for row in csv.DictReader(stream)
                    if row["stage"]==PAIRED[stage] and row["case"]==case and int(row["dose"])==dose}
        check(set(rows)==set(groups), "paired reference groups")
        metrics = evaluate(x,groups)
        for key,values in metrics.items():
            ref = np.array([float(rows[g][key]) for g in groups])
            check(np.allclose(values,ref,equal_nan=True,rtol=0.,atol=1.e-12), "paired "+key)
        return dict(reference="matched_quantiles.csv", matching_metrics=len(metrics))
    if case not in ("original_on","mixed","branch","silent"):
        return {}
    ref = model.label(job)
    folder = ROOT/"ramified" if stage=="replication" and case=="original_on" else legacy.OUT
    with opened(folder/"runs"/(ref+".npz")) as z:
        names = set(z.files)-{"meta","groups"}
        check(np.array_equal(z["groups"],groups), "previous groups")
        for name in names:
            check(np.array_equal(z[name],x[name]), "previous "+name)
    return dict(reference=folder.name+"/"+ref, matching_arrays=len(names))


def audit_one(job, audit):
    cohort, case, dose, radius, groups = job
    key = model.label(job)
    n = 8*len(groups)
    def check(condition, msg):
        if not condition:
            raise ValueError(f"{key} failed {msg}")

    shape = dict(soma=(n, 2), tips=(721, n, 6, 2), enabled=(720, n, 6), caps=(n, 6), expr=(n,))
    if case != "original_on":
        shape["mass_error"] = ()
        for name in ("length", "angle", "shrinking", "daughter_enabled"):
            shape[name] = (721, n, 6)
        for name in ("branch_target", "anchor", "occ", "pip", "surface12"):
            shape[name] = (720, n, 6 if name in ("branch_target", "anchor") else 13)
        shape.update(flux=(720,n,13), ca=(720,n), gate=(721,n), pool=(721,n),
                     refill=(720,n), sources=(720,n,13,3,2), background=(720,n,13,2),
                     limited=(720,))
    if case in TAU:
        shape.update(local_ca=(720,n,12),site_gate=(721,n,13))
    sources = {p:digest(p) for p in FILES if not p.endswith("ramified_score.py")}
    if dose:
        path = f"results/priority60/fields/field_{dose}_100.npz"
        sources[path] = digest(path)
    with opened(OUT/"runs"/(key+".npz")) as z:
        expected = dict(cohort=cohort, case=case, dose=dose, radius=radius, groups=list(groups),
                        tau=TAU.get(case), quantiles=cohort in PAIRED, sources=sources)
        check(json.loads(z["meta"].item()) == expected, "design and source hashes")
        check(np.array_equal(groups, z["groups"]), "group labels")
        check(set(z.files)==set(shape)|{"meta","groups"}, "saved arrays")
        data = {k:z[k] for k in shape}
    for name, size in shape.items():
        q = data[name]
        check(q.shape == size and np.isfinite(q).all(), name+" shape and finiteness")
        if name in ("enabled", "shrinking", "daughter_enabled"):
            check(q.dtype == bool, name+" type")
    soma, tips, caps = (data[k] for k in ("soma", "tips", "caps"))
    cfg = model.p.setting("pause11", "on" if case == "original_on" else "off")
    check(np.array_equal(data["expr"], starts(groups)[0]), "seeded expression")
    check(np.array_equal(caps, np.vstack([model.p.f.limits(70000+g, cfg.motor, 8)
                                          for g in groups])), "seeded caps")
    mass = float(data["mass_error"]) if "mass_error" in data else None
    check(mass is None or 0. <= mass <= 1.e-8, "recorded mass error")
    offset = tips-soma[:, None]
    ell = np.linalg.norm(offset, axis=-1)
    total = (ell+data.get("length", 0.)).sum(-1).max()
    check(ell.min() >= 5.-TOL and ell.max() <= 60.+TOL and total <= 240.+TOL, "cell budget")
    speed = np.linalg.norm(np.diff(tips, axis=0), axis=-1)*12.
    excess = np.max(speed-caps, initial=0.)
    paused = speed[~data["enabled"]].max(initial=0.)
    check(max(excess, paused) <= TOL, "primary speed and pauses")
    shortest = np.inf
    for j, g in enumerate(groups):
        s = slice(8*j, 8*j+8)
        start_soma, start_tips = start(g, radius)
        check(np.array_equal(soma[s], start_soma) and
              np.allclose(tips[0, s], start_tips, atol=1.e-10, rtol=0.), "seeded geometry")
        result = audit(soma[s], tips[:, s])
        check(all(result[k+"_intervals"] == 0 for k in KINDS), "primary sweep")
        shortest = min(shortest, result["shortest_um"])
    row = dict(key=key, cells=n, case=case, mass_error=mass, peak_total=float(total),
               shortest_um=shortest, primary_excess=float(excess), paused_speed=float(paused))
    if case == "original_on":
        ref = permission((case, dose, radius, groups), soma, tips, cfg)
        check(np.array_equal(ref, data["enabled"]), "priority switch replay")
    if case != "original_on":
        row.update(release(data,case,check))
        soma_atp, stats = inputs(data,case,dose,offset,ell,check)
        row.update(stats)
        row.update(legacy.switches(data,groups,soma_atp,check))
        row.update(daughters(data,offset,check))
        check(row["peak_path"] <= 60.+TOL, "daughter path")
    row.update(compare_reference(data,job,check))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait",type=int,default=0)
    parser.add_argument("--available",action="store_true")
    args = parser.parse_args()
    jobs = {model.label(job):job for job in model.design()}
    if len(jobs)!=21:
        raise ValueError("Check the 21-condition plan")
    deadline = monotonic()+args.wait
    done = {}
    with compiled() as audit:
        while True:
            paths = {p.stem:p for p in (OUT/"runs").glob("*.npz")}
            if paths.keys()-jobs.keys():
                raise ValueError(f"Unexpected archives {paths.keys()-jobs.keys()}")
            for key,path in sorted(paths.items()):
                token = path.stat().st_mtime_ns
                if key not in done or done[key][0]!=token:
                    done[key] = token,audit_one(jobs[key],audit)
                    print("Verified",key,flush=True)
            if paths.keys()==jobs.keys() or args.available:
                break
            if monotonic()>=deadline:
                raise ValueError(f"Missing {jobs.keys()-paths.keys()}")
            sleep(8.)
    rows = [done[k][1] for k in sorted(paths)]
    if len(rows)==len(jobs):
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (OUT/"audit.csv").open("w",encoding="utf8",newline="") as stream:
            writer = csv.DictWriter(stream,keys)
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows),"of",len(jobs),"verified")


if __name__=="__main__":
    main()

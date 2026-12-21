"""Audit archived trajectories, self-source balance, receptor inputs and switches.

Run from model/ with python -B tools/autocrine_audit.py. No motion is simulated.
All archived sites are reconstructed using same-cell history. A separate NumPy
calculation checks the compiled sampler on a rotating subset of cells. The
chemistry prefix is replayed using the original solver and reconstructed inputs.
"""
import argparse
import csv
import json
import os

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

import autocrine as model
import autocrine_field as af
from autocrine_colab import FILES
from clear_audit_kernel import compiled, KINDS
from membrane_compare_verify import ROOT, field, opened, permission, starts
from p2feedback_verify import permission_replay, start
from ramified_audit import daughters, digest

OUT = model.OUT
TOL = 1.e-7
CASES = dict(branch=[0.,.5], silent=[1.,.5], zero_off=[0.,.5], soma=[1.,1.],
             tips=[1.,0.], mixed=[1.,.5], weak=[.25,.5], strong=[4.,.5])


def release(x, case, check):
    gain, share = CASES[case]
    ca, r, q, flow, refill = (x[k] for k in ("ca","gate","pool","flux","refill"))
    check(ca.min()>0. and r.min()>=0. and r.max()<=1. and q.min()>=0. and q.max()<=1.,
          "calcium, activation or pool range")
    check(not r[0].any() and (q[0]==1.).all() and not flow[0].any(), "initial conditions")
    check(flow.min()>=0. and refill.min()>=0., "negative source")
    baseline = 1./(1.+(.2/.08)**4)
    act = np.maximum(0., 1./(1.+(.2/ca)**4)-baseline)/(1.-baseline)
    gate = r[:-1]+(1.-np.exp(-.25))*(act-r[:-1]) if gain else 0.
    gate_error = abs(gate-r[1:]).max()
    check(gate_error<1.e-12, "delayed calcium gate")
    # Reconstruct the analytical solution of the pool ODE and its integral.
    lam = 1./600.+r[:-1]/6.
    eq = 1./(600.*lam)
    end = eq+(q[:-1]-eq)*np.exp(-5.*lam)
    mean = eq+(q[:-1]-eq)*(-np.expm1(-5.*lam))/(5.*lam)
    check(abs(end-q[1:]).max()<1.e-12, "pool dynamics")
    check(abs(refill-(1.-mean)*gain*150000./120.).max()<1.e-8, "pool refill")
    err = abs(5.*flow.sum(-1)+gain*150000.*np.diff(q,axis=0)-refill).max()
    check(err<1.e-8, "released and refilled mass")
    d = x["length"][:-1]
    weights = np.concatenate((np.ones_like(d), d/(d+2.)),axis=-1)
    total = gain*25000.*r[:-1]*mean
    tip = total[...,None]*(1.-share)*weights/weights.sum(-1,keepdims=True)
    check(abs(flow[:,:,0]-total*share).max()<1.e-9 and abs(flow[:,:,1:]-tip).max()<1.e-9,
          "per-emitter allocation")
    check(not flow[:,:,7:][d==0.].any(), "absent daughter released ATP")
    if case in ("branch","zero_off","silent"):
        check(not flow.any() and not x["sources"].any() and (q==1.).all(), "silent control")
    else:
        check(total.sum(0).min()>0., "missing emission")
    return dict(gate_error=gate_error, pool_mass_error=err, min_pool=q.min(),
                peak_ca=ca.max(), peak_rate=total.max())


def own_reference(history, sites):
    """Direct source-to-receiver distances for one cell with no population axis."""
    out = np.zeros((13,3,2))
    hist = history.reshape(-1,3)
    idx = np.flatnonzero(hist[:,2])
    if len(idx):
        lag, src = divmod(idx,13)
        r = np.linalg.norm(sites[None]-hist[idx,None,:2],axis=2)*10.
        a = r.astype(int)
        part = np.where(src[:,None]==0,0,np.where(src[:,None]==np.arange(13),1,2))
        tab = af.table()[lag[:,None],(src!=0).astype(int)[:,None],a]
        nxt = af.table()[lag[:,None],(src!=0).astype(int)[:,None],a+1]
        values = hist[idx,None,2,None]*(tab+(nxt-tab)*(r-a)[...,None])
        for k in range(3):
            out[:,k] = (values*(part==k)[...,None]).sum(0)
    return out


def inputs(x, dose, offset, ell, check):
    """Replay all field reads, including the 24 opposing probes and inactive slots."""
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
    state = model.TreeMembrane(p.params("adapted"),mo,x["expr"][idx],ell[0,idx],dose)
    check(abs(state.rest[28]-.08)<1.e-12, "resting calcium")
    src_err = bg_err = chem_err = independent = peak = excess = peak_b = 0.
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
        independent = max(independent, abs(recorded[j]-own_reference(history[j],sites[j])).max())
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
        add = af.sample(history,pts)
        src_err = max(src_err,abs(add[:,:13]-recorded.sum(2)).max())
        a,b = (bg+add).transpose(2,0,1)
        cap[t] = (a[:,:7]>limit).sum()+(a[:,13:]>limit).sum()
        peak, excess = max(peak,a.max()), max(excess,a.max()-limit)
        a = np.minimum(a,limit)
        peak_b = max(peak_b,(b+.01*a).max())
        soma_atp[t] = a[:,:1]
        if t<24:
            def read(lo,hi):
                return tuple(z[idx,lo:hi].reshape(len(idx),6,-1) for z in (a,b))
            def sample(f):
                check(np.allclose(f,frac,rtol=0.,atol=1.e-12), "shaft fractions")
                return read(37,97)
            state(ell[t,idx],dict(A=a[idx,:7],B=b[idx,:7]),sample,d[idx],read(97,None))
            for key in ("occ","pip","anchor","surface12","ca"):
                actual = state.y[:,28] if key=="ca" else getattr(state,key)
                chem_err = max(chem_err,abs(actual-x[key][t,idx]).max())
    check(src_err<1.e-9 and independent<1.e-9, "same-cell source decomposition")
    check(bg_err<1.e-7, "focal background")
    check(np.array_equal(cap,x["limited"]) and peak_b<=limit, "lookup limits")
    check(chem_err<1.e-8 and state.mass_error<1.e-8, "receptor and calcium prefix")
    return soma_atp, dict(source_error=src_err, isolate_error=independent, background_error=bg_err,
             limited_reads=cap.sum(), total_reads=109*n*720, raw_atp_max=peak,
             cap_excess=excess, effective_adp_max=peak_b, replay_error=chem_err,
             replay_mass=state.mass_error)


def switches(data, groups, a, check):
    """Reconstruct both switches, birth eligibility, side and withdrawal."""
    d, theta, shrinking, active, signal, pip, anchor, measured = (
        data[k] for k in ("length", "angle", "shrinking", "daughter_enabled",
                          "occ", "pip", "anchor", "branch_target"))
    live = d > 0.
    before, after = live[:-1], live[1:]
    born, lost = ~before & after, before & ~after
    check(not (live[0] | shrinking[0] | active[0]).any(), "initial daughters")
    check(not ((~live) & (active | shrinking | (theta != 0.))).any(), "inactive state")
    check(np.all((d == 0.) | ((d >= 1.e-8) & (d <= 13.75+1.e-10))), "length range")
    for x in (signal, pip, anchor, measured):
        check(x.min() >= -1.e-10 and x.max() <= 1.+1.e-10, "signaling range")
    surface = data["surface12"]
    check((surface[..., :7] > 0.).all() and (surface[..., 7:] > 0.).sum() == before.sum(),
          "surface inventory")
    for x in (signal, pip, surface):
        check(np.all(x[..., 7:][~before] == 0.), "absent daughter chemistry")
    p0 = .57+(.24-.57)*a**2/(a**2+28.**2)
    gain = pip[..., 1:]/(pip[..., 1:]+.1)
    drive = np.maximum(0., signal[..., 1:]-signal[..., :1])*gain
    p = p0+(1.-p0)*drive**2/(drive**2+.02**2)
    discrepancy = float(abs(p[..., 6:]-measured).max())
    check(discrepancy < 1.e-11, "daughter activation targets")
    check(np.array_equal(permission_replay(p[..., :6], groups), data["enabled"]),
          "primary switch replay")
    draws = np.concatenate([np.random.default_rng([539177, g]).random((720, 8, 6, 4))
                            for g in groups], axis=1)
    sprout, loss = .12, 1.
    rate = .004+sprout*anchor*gain[..., :6]
    candidate = (~before) & (sprout > 0.) & (draws[..., 0] < -np.expm1(-rate/12.))
    check(not (born & ~candidate).any(), "unrequested birth")
    side = draws[..., 1]-.5
    angle = np.where(born, np.sign(side)*np.deg2rad(25.+80.*abs(side)), theta[:-1])
    check(np.allclose(angle[after], theta[1:][after], atol=1.e-12, rtol=0.), "birth or turn angle")
    strength = signal[..., 7:]*gain[..., 6:]
    rate = loss*(.05+.2*(1.-strength))
    withdraw = before & (shrinking[:-1] | (draws[..., 2] < -np.expm1(-rate/12.)))
    check(np.array_equal(withdraw & after, shrinking[1:]), "committed withdrawal")
    decay = np.exp(-5./30.)
    on = before & ~withdraw & (draws[..., 3] < decay*active[:-1]+(1.-decay)*p[..., 6:])
    check(np.array_equal(on & after, active[1:]), "daughter switch replay")
    change = np.diff(d, axis=0)
    upper = np.where(born, .1, .2*(.2+.8*gain[..., 6:])*on)
    check(np.all(change <= upper+TOL) and change.min() >= -.2-TOL, "elongation or withdrawal")
    return dict(requested_births=int(candidate.sum()), births=int(born.sum()),
                pruned=int(lost.sum()), mechanical_losses=int((lost & ~withdraw).sum()),
                target_error=discrepancy)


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
    if case in CASES:
        for name in ("length", "angle", "shrinking", "daughter_enabled"):
            shape[name] = (721, n, 6)
        for name in ("branch_target", "anchor", "occ", "pip", "surface12"):
            shape[name] = (720, n, 6 if name in ("branch_target", "anchor") else 13)
        shape.update(flux=(720,n,13), ca=(720,n), gate=(721,n), pool=(721,n),
                     refill=(720,n), sources=(720,n,13,3,2), background=(720,n,13,2),
                     limited=(720,))
    sources = {p:digest(p) for p in FILES if not p.endswith("ramified_score.py")}
    if dose:
        path = f"results/priority60/fields/field_{dose}_100.npz"
        sources[path] = digest(path)
    with opened(OUT/"runs"/(key+".npz")) as z:
        expected = dict(cohort=cohort, case=case, dose=dose, radius=radius, groups=list(groups),
                        release=CASES.get(case), sources=sources)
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
    if case in CASES:
        row.update(release(data,case,check))
        soma_atp, stats = inputs(data,dose,offset,ell,check)
        row.update(stats)
        row.update(switches(data,groups,soma_atp,check))
        row.update(daughters(data,offset,check))
        check(row["peak_path"] <= 60.+TOL, "daughter path")
    if case in ("original_on","branch","zero_off","silent"):
        old_case = "original_on" if case=="original_on" else "branch"
        old_stage = "grid" if cohort=="dose" else cohort
        ref = model.label((old_stage,old_case,dose,radius,groups))
        with opened(ROOT/"ramified"/"runs"/(ref+".npz")) as z:
            names = set(z.files)-{"meta","groups"}
            check(np.array_equal(z["groups"],groups), "previous groups")
            for name in names:
                check(np.array_equal(z[name],data[name]), "previous "+name)
        row.update(reference=ref, matching_arrays=len(names))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--available",action="store_true",help="Check currently available jobs")
    args = parser.parse_args()
    jobs = {model.label(job):job for job in model.design()}
    paths = {p.stem for p in (OUT/"runs").glob("*.npz")}
    if paths-jobs.keys() or (not args.available and jobs.keys()-paths):
        raise ValueError(f"Unexpected {paths-jobs.keys()} or missing {jobs.keys()-paths}")
    with compiled() as audit:
        rows = []
        for key in sorted(paths):
            row = audit_one(jobs[key],audit)
            print("Verified",key,"limited reads",row.get("limited_reads"),flush=True)
            rows.append(row)
    if len(rows)==len(jobs):
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (OUT/"audit.csv").open("w",encoding="utf8",newline="") as stream:
            writer = csv.DictWriter(stream,keys)
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows),"of",len(jobs),"verified")


if __name__=="__main__":
    main()

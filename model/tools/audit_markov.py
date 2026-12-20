"""Audit the v0.8 receptor models without changing their parameters or solver.

Run from model/ with Python 3.11 and the project's pinned NumPy and SciPy.
The standalone check raises on failures and writes only into results/math_audit.
"""
from pathlib import Path
import csv
import math
import sys

import numpy as np
from scipy.linalg import expm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "math_audit"
sys.path.insert(0, str(ROOT / "migration"))
from migration_model import load_default, tip_speed_params

DOSES_UM = (0., .001, .01, .1, .5, 1., 3., 10., 30., 100., 300., 1000., 3000., 3100., 5000., 10000.)
TIMES = (.001, .1, 5.)
DRIVE = {"P2Y": 1000., "P2Y12": 300.}
# Cycles visit the named nodes in order and return to the start.
GATING = ("C2", "C3", "O3", "O2")
TREE = (("C0", "C1"), ("C1", "C2"), ("C2", "C3"), ("C2", "O2"), ("C3", "O3"))
CYCLES = {
    "P2X4": [GATING, ("O2", "O3", "D3", "D2"),
             ("C0", "C1", "C2", "O2", "D2", "D1", "D0")],
    "P2X7": [tuple(x + "_" + tier for x in GATING) for tier in ("N", "S")]
            + [(a+"_N", b+"_N", b+"_S", a+"_S") for a,b in TREE],
    "P2Y": [("R", "RA", "RAd", "Rd")],
    "P2Y12": [("R", "RA", "RAd", "Rd")],
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def channels():
    for name in ("p2x_markov.py", "ca_cascade.py", "ca_params.json", "fitted_params.json"):
        require((ROOT/"p2x_markov"/name).read_bytes() == (ROOT/"migration"/"vendor"/name).read_bytes(),
                f"Different base and pinned files for {name}")
    cell = load_default(tip_speed_params())
    return {"P2X4": cell.m4, "P2X7": cell.m7, "P2Y": cell.my, "P2Y12": cell.m12}


def check_generator(q):
    require(q.ndim == 2 and q.shape[0] == q.shape[1] and np.isfinite(q).all(), "Bad generator")
    off = q.copy()
    np.fill_diagonal(off, 0.)
    require(off.min() >= 0 and q.diagonal().max() <= 0, "Invalid rate sign")
    err = np.abs(q.sum(axis=1))
    require((err <= 1e-13 * np.maximum(-q.diagonal(), 1.)).all(), "Probability leaks")
    return err.max()


def rates(name,m):
    """Export actual directed rates, including binding-site multiplicities."""
    edges = []
    for i, source in enumerate(m.states):
        for j, target in enumerate(m.states):
            if i==j or not (m.Q0[i,j] or m.Q1[i,j]):
                continue
            edges.append(dict(model=name,origin=source,destination=target,
                              constant_per_s=m.Q0[i,j],binding_per_M_s=m.Q1[i,j],
                              rate_at_1uM_per_s=m.Q(1e-6)[i,j],
                              reverse_at_1uM_per_s=m.Q(1e-6)[j,i]))
    return edges


def sensor_comparison(m):
    """Prescribed field at 40 µm. Compare patch fractions with raw kinetic states."""
    rows = []
    for dose in (100.,1000.,3000.,10000.):
        local = dose*math.exp(-39./200.)/40.
        drive = (.3+tip_speed_params().atp_rel)*local
        kd = tip_speed_params().koff/tip_speed_params().kon*1e6
        q = drive/(drive+kd)
        for step in (5.,30.,1800.,None):
            a = drive*1e-6
            p = m.steady_state(a) if step is None else m.steady_state(0.) @ expm(m.Q(a)*step)
            check_probabilities(p)
            available = p[0]+p[1]
            rows.append(dict(source_ATP_uM=dose,local_ATP_uM=local,agonist_uM=drive,
                        time_s=step if step is not None else "steady",patch_q=q,
                        kinetic_available=available,kinetic_RA=p[1],
                        kinetic_conditional_RA=p[1]/available,
                        expected_unbound_per_2048=2048*(1.-q)))
    return rows


def check_probabilities(p, tol=1e-10):
    require(np.isfinite(p).all() and p.min() >= -tol and p.max() <= 1+tol, "Out of probability range")
    err = np.max(np.abs(p.sum(axis=-1)-1.))
    require(err <= tol, "Probability does not sum to one")
    return err


def cycle_basis(name, m):
    """Check the cycle vectors span the full cycle space on the connected graph."""
    q = m.Q(1e-6)
    edges = list(zip(*np.where(np.triu(q, 1) > 0)))
    require(np.array_equal(q>0, q.T>0), "Missing reverse rate")
    incidence = np.zeros((len(edges),len(m.states)))
    for k,(i,j) in enumerate(edges):
        incidence[k,i],incidence[k,j] = -1,1
    require(np.linalg.matrix_rank(incidence)==len(m.states)-1, "Disconnected receptor graph")
    vectors = np.zeros((len(CYCLES[name]),len(edges)))
    result = []
    for k,cycle in enumerate(CYCLES[name]):
        indices = [m.idx[x] for x in cycle]
        oriented = list(zip(indices,indices[1:]+indices[:1]))
        for i,j in oriented:
            vectors[k,edges.index((min(i,j),max(i,j)))] += 1 if i<j else -1
        result.append(oriented)
    require(not (vectors @ incidence).any(), "Open cycle")
    require(np.linalg.matrix_rank(vectors)==len(result)==len(edges)-len(m.states)+1,
            "Incomplete or dependent cycles")
    return result


def log_ratio(q, oriented):
    """Log of product of clockwise rates divided by product of reverse rates."""
    require(all(q[i,j]>0 and q[j,i]>0 for i,j in oriented), "Cycle contains a disabled transition")
    return math.fsum(math.log(q[i,j])-math.log(q[j,i]) for i,j in oriented)


def check_cycles(name, m):
    for q in (m.Q0,m.Q1):
        check_generator(q)
    require(not np.any((m.Q0>0) & (m.Q1>0)), "Expected pure constant or first-order ligand rate")
    records = []
    for cycle, edges in zip(CYCLES[name], cycle_basis(name,m), strict=True):
        forward = sum(int(m.Q1[i,j]>0) for i,j in edges)
        reverse = sum(int(m.Q1[j,i]>0) for i,j in edges)
        require(forward==reverse, "Unmatched ligand powers")
        logs = [log_ratio(m.Q(x*1e-6),edges) for x in DOSES_UM if x>0]
        err = max(abs(r-math.log(DRIVE.get(name,1.))) for r in logs)
        require(err<1e-11, f"Unexpected cycle bias in {name} {cycle}")
        records.append(dict(model=name,cycle=" -> ".join((*cycle,cycle[0])),
                            forward_ligand_power=forward,reverse_ligand_power=reverse,
                            forward_over_reverse=math.exp(logs[0]),max_abs_log_error=err))
    return records


def independent_stationary(name, m, a):
    """Statistical weights for P2X, normalized linear equations for driven P2Y."""
    if name in DRIVE:
        mat = m.Q(a).T.copy()
        mat[-1] = 1.
        return np.linalg.solve(mat, np.eye(len(mat))[-1])
    p = m.params
    w = {}
    for suffix in (("",) if name=="P2X4" else ("_N","_S")):
        def rate(label):
            return getattr(p, label+suffix)
        x = a * rate("kon") / rate("koff")
        tier = p.Lambda0 if suffix=="_S" else 1.
        for n in range(4):
            w[f"C{n}"+suffix] = tier*math.comb(3,n)*x**n
        for n in (2,3):
            w[f"O{n}"+suffix] = w[f"C{n}"+suffix]*rate(f"beta{n}")/rate(f"alpha{n}")
    if name=="P2X4":
        # Infer D0/C0 by the three-ligand path, independent of derived dr2 and rC.
        z = (p.kon*p.koff_d/(p.koff*p.kon_d))**3 * p.beta3/p.alpha3 * p.d3/p.dr3
        for n in range(4):
            w[f"D{n}"] = z*math.comb(3,n)*(a*p.kon_d/p.koff_d)**n
    weights = np.array([w[s] for s in m.states])
    return weights/weights.sum()


def uniformized(q,h):
    """Poisson mixture of stochastic jumps, scaled so each mean is <= 1."""
    lam = max(-q.diagonal())
    eye = np.eye(len(q))
    if not lam or not h:
        return eye
    levels = max(0, math.ceil(math.log2(lam*h)))
    mu = lam*h/(2**levels)
    jump = eye+q/lam
    check_probabilities(jump)
    term = math.exp(-mu)*eye
    ans = term.copy()
    # For mu <= 1, the tail after k=22 is < 5e-23 before squaring.
    for k in range(1,23):
        term = (term @ jump)*(mu/k)
        ans += term
    for _ in range(levels):
        ans = ans @ ans
    return ans


def audit_channel(name, m):
    records = []
    for dose in DOSES_UM:
        a = dose*1e-6
        q = m.Q(a)
        q_err = check_generator(q)
        pi = m.steady_state(a)
        check_probabilities(pi)
        ref = independent_stationary(name,m,a)
        check_probabilities(ref)
        stat_err = np.max(np.abs(pi-ref))
        residual = np.max(np.abs(pi @ q))
        require(stat_err<1e-8 and residual<1e-9, f"Stationarity failed at {name} {dose}")
        flow = pi[:,None]*q
        net = flow-flow.T
        if name in DRIVE:
            currents = np.array([net[i,(i+1)%4] for i in range(4)])
            require(np.ptp(currents)<1e-9, "Inconsistent cycle current")
            require(currents.mean()>0 if dose else abs(currents.mean())<1e-12, "Unexpected drive")
        else:
            require(np.max(np.abs(net))<1e-9, "Unbalanced P2X stationary flux")
        for dt in TIMES:
            t = expm(q*dt)
            err = check_probabilities(t)
            alt = uniformized(q,dt)
            ref_err = np.max(np.abs(t-alt))
            require(ref_err<2e-9, "Independent propagators disagree")
            # The two Kolmogorov forms are equal for a fixed ligand level.
            fb = np.max(np.abs(t@q-q@t))/max(1.,np.max(np.abs(q)))
            require(fb<1e-10, "Forward/backward equations disagree")
            split = expm(q*(dt*.4)) @ expm(q*(dt*.6))
            semi = np.max(np.abs(t-split))
            require(semi<1e-9, "Time subdivision failed")
            if name not in DRIVE:
                joint = pi[:,None]*t
                require(np.max(np.abs(joint-joint.T))<1e-9, "Reversible transition check failed")
            records.append(dict(model=name,ligand_uM=dose,dt_s=dt,
                                max_abs_Q_rowsum=q_err,minimum_P=t.min(),maximum_P=t.max(),
                                max_abs_P_rowsum_error=err,forward_backward_scaled=fb,
                                semigroup_error=semi,uniformization_error=ref_err,
                                minimum_stationary=pi.min(),stationary_sum_error=abs(pi.sum()-1),
                                stationary_null_error_per_s=residual,independent_stationary_error=stat_err,
                                max_abs_stationary_net_flux_per_s=np.max(np.abs(net)),
                                cycle_flux_per_s=currents.mean() if name in DRIVE else ""))
    return records


def exposure(name, m):
    """Check a pulse and wash in both chronological and backward event order."""
    doses = (0., 1., 100., 10000., 0., 1000., 0.)
    durations = (.5, 2., 2., 5., 60., 2., 30.)
    protocol = [(h,a*1e-6,.01) for a,h in zip(doses,durations)]
    time,p = m.simulate(protocol)
    err = check_probabilities(p,tol=2e-9)
    event = (m.g_rel>0).astype(float)
    tlist = [expm(m.Q(a)*h) for h,a,_ in protocol]
    backward = event.copy()
    for transition in reversed(tlist):
        backward = transition @ backward
    dual = abs(p[0] @ backward-p[-1] @ event)
    require(dual<2e-9, "Terminal event probability disagrees")
    return dict(model=name,samples=len(time),min_p=p.min(),max_p=p.max(),
                max_abs_sum_error=err,terminal_event_probability=p[-1]@event,
                forward_backward_event_error=dual)


def main():
    cycle_rows,checks,traces,edges = [],[],[],[]
    models = channels()
    for name,m in models.items():
        cycle_rows.extend(check_cycles(name,m))
        edges.extend(rates(name,m))
        rows = audit_channel(name,m)
        checks.extend(rows)
        pulse = exposure(name,m)
        traces.append(pulse)
        print(name, "states",len(m.states),"cycles",len(CYCLES[name]),
              "row error",max(r["max_abs_P_rowsum_error"] for r in rows),
              "pulse sum error",pulse["max_abs_sum_error"])
    save("cycles.csv",cycle_rows)
    save("markov.csv",checks)
    save("pulse.csv",traces)
    save("rates.csv",edges)
    save("sensor.csv",sensor_comparison(models["P2Y12"]))


if __name__=="__main__":
    main()

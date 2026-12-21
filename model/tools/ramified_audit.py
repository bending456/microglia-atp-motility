"""Audit saved tree trajectories without running the simulation.

Reconstruct stochastic decisions from saved chemistry and independent draws.
Check primary sweeps with the separate polynomial intersection kernel. For
side branches, recheck the continuous separation certificate on the archived
paths, including births and deaths, and independently measure tip speeds.
"""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
from time import monotonic, sleep

import numpy as np

from clear_audit_kernel import compiled, KINDS
from membrane_compare_verify import ROOT, field, opened, permission, starts
from p2feedback_verify import permission_replay, start
import ramified as model
from ramified_geometry import check_step
from ramified_colab import FILES, ROOT as MODEL_ROOT


OUT = ROOT/"ramified"
TOL = 1.e-7
RATES = {"branch": [.12, 1.], "sparse": [.06, 1.], "dense": [.24, 1.],
         "fast_loss": [.12, 2.], "slow_loss": [.12, .5], "disabled": [0., 0.]}


@lru_cache(None)
def digest(path):
    return sha256((MODEL_ROOT/path).read_bytes()).hexdigest()


def switches(data, groups, case, dose, check):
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
    _, grid, atp, _ = field(dose)
    radius = np.linalg.norm(data["soma"], axis=-1)
    a = np.array([np.interp(-1./radius, grid, row) for row in atp])[..., None]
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
    sprout, loss = RATES[case]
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


def daughters(data, offset, check):
    soma, d, angle, caps = (data[k] for k in ("soma", "length", "angle", "caps"))
    # Reconstruct in polar form, independently of the endpoint helper.
    phi = np.arctan2(offset[..., 1], offset[..., 0])
    radii = .75*np.linalg.norm(offset, axis=-1)+1.25
    xy = radii*np.exp(1j*phi)+d*np.exp(1j*(phi+angle))
    mask = (d[1:] > 0.) | (d[:-1] > 0.)
    speeds = abs(np.diff(xy, axis=0))*12.
    excess = np.max((speeds-caps)[mask], initial=0.)
    check(excess <= TOL, "absolute secondary tip speed")
    # Pack consecutive frames as independent blocks, with eight cells each.
    for i in range(0, 720, 24):
        a, b = slice(i, i+24), slice(i+1, i+25)
        theta = np.where(d[a] > 0., angle[a], angle[b])
        check_step(np.tile(soma, (24, 1)), offset[a].reshape(-1, 6, 2),
                   offset[b].reshape(-1, 6, 2), d[a].reshape(-1, 6), d[b].reshape(-1, 6),
                   theta.reshape(-1, 6), np.tile(caps, (24, 1)))
    return dict(secondary_excess=float(excess), daughter_steps=int(mask.sum()),
                peak_daughter=float(d.max()), peak_path=float((radii+d).max()))


def replay_chemistry(data, dose, check):
    """Replay the first two minutes from positions with the same receptor solver.

    Select the cell with most occupied side-branch bins in each preparation
    to exercise branch transfers. This is a numerical check, not a sample
    used to estimate population statistics.
    """
    span = 24
    count = (data["length"][:span] > 0.).sum((0, 2)).reshape(-1, 8)
    idx = 8*np.arange(len(count))+count.argmax(axis=1)
    soma = data["soma"][idx]
    pos = data["tips"][:span, idx]
    d, angle = data["length"][:span, idx], data["angle"][:span, idx]
    L = np.linalg.norm(pos-soma[:, None], axis=-1)
    _, grid, ATP, ADP = field(dose)
    mp = model.p.f.params("adapted")
    mo = model.p.f.projected_params(w_rep=2., allow_transitions=False, tnf_on=False,
                                    ell_min=5., tau_expr=np.inf)
    state = model.TreeMembrane(mp, mo, data["expr"][idx], L[0], dose)
    error = mass = 0.
    for t in range(span):
        def read(points):
            inv = -1./np.maximum(np.linalg.norm(points, axis=-1), 1.)
            return np.interp(inv, grid, ATP[t]), np.interp(inv, grid, ADP[t])
        def shaft(frac):
            r = 5.+(L[t]-5.)[..., None]*frac
            return read(soma[:, None, None]+unit[:, :, None]*r[..., None])
        unit = (pos[t]-soma[:, None])/L[t, ..., None]
        base = soma[:, None]+unit*(.75*L[t]+1.25)[..., None]
        phi = np.arctan2(unit[..., 1], unit[..., 0])+angle[t]
        vector = d[t, ..., None]*np.stack([np.cos(phi), np.sin(phi)], axis=-1)
        samples = base[:, :, None]+vector[:, :, None]*np.array([1./6, .5, 1.])[:, None]
        a, b = read(np.concatenate([soma[:, None], pos[t]], axis=1))
        state(L[t], dict(A=a, B=b), shaft, d[t], read(samples))
        for name in ("occ", "pip", "surface12", "anchor"):
            diff = np.abs(getattr(state, name)-data[name][t, idx])
            error = max(error, float(diff.max()))
        for j, codes in enumerate((slice(0, 4), slice(4, 14))):
            total = state.pop[..., codes].sum((1, 2))+state.pool[:, j]
            mass = max(mass, float(abs(total-1.5).max()))
    check(error < 1.e-8 and mass < 1.e-8, "chemistry prefix and receptor conservation")
    return dict(replay_error=error, replay_mass=mass, replay_branch_steps=int(count.max(1).sum()))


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
    if case in RATES:
        for name in ("length", "angle", "shrinking", "daughter_enabled"):
            shape[name] = (721, n, 6)
        for name in ("branch_target", "anchor", "occ", "pip", "surface12"):
            shape[name] = (720, n, 6 if name in ("branch_target", "anchor") else 13)
    sources = {p:digest(p) for p in FILES if not p.endswith("ramified_score.py")}
    if dose:
        path = f"results/priority60/fields/field_{dose}_100.npz"
        sources[path] = digest(path)
    with opened(OUT/"runs"/(key+".npz")) as z:
        expected = dict(cohort=cohort, case=case, dose=dose, radius=radius, groups=list(groups),
                        rates=RATES.get(case), sources=sources)
        check(json.loads(z["meta"].item()) == expected, "design and source hashes")
        check(np.array_equal(groups, z["groups"]), "group labels")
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
    if case in RATES:
        row.update(switches(data, groups, case, dose, check))
        row.update(daughters(data, offset, check))
        row.update(replay_chemistry(data, dose, check))
        check(row["peak_path"] <= 60.+TOL, "daughter path")
    if case in ("original_on", "local", "disabled"):
        ref = "local" if case == "disabled" else case
        f = ROOT/"p2feedback"/"runs"/f"{ref}_{dose}_{radius}_{groups[0]}_focal.npz"
        with opened(f) as z:
            for name in ("soma", "caps", "expr", "enabled", "tips"):
                check(np.array_equal(data[name], z[name]), "reference "+name)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--available", action="store_true", help="Check a partial run directory")
    mode.add_argument("--wait", type=int, default=0, metavar="SECONDS",
                      help="Audit completed files while a batch is running, with a timeout")
    args = parser.parse_args()
    jobs = {model.label(job):job for job in model.design()}
    deadline = monotonic()+args.wait
    verified = {}
    with compiled() as audit:
        while True:
            paths = {p.stem:p for p in (OUT/"runs").glob("*.npz")}
            if paths.keys()-jobs.keys():
                raise ValueError(f"Unexpected {sorted(paths.keys()-jobs.keys())}")
            for key in sorted(paths):
                token = paths[key].stat().st_mtime_ns
                if key not in verified or verified[key][0] != token:
                    verified[key] = token, audit_one(jobs[key], audit)
                    print("Verified", key, flush=True)
            if paths.keys() == jobs.keys() or (paths and args.available):
                break
            if monotonic() >= deadline:
                raise ValueError(f"Missing {sorted(jobs.keys()-paths.keys())}")
            sleep(8.)
    rows = [verified[k][1] for k in sorted(paths)]
    keys = list(dict.fromkeys(k for row in rows for k in row))
    if paths.keys() == jobs.keys():
        with (OUT/"audit.csv").open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, keys)
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows), "of", len(jobs), "verified")


if __name__ == "__main__":
    main()

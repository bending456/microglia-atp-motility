"""Paired full BDF and accelerated runs with a bound on each tip's 5 s displacement.

Run with MORPHO_KERNEL set to the hierarchy library. Each solver yields four
observations, from both CA1 protocols at movie end or first sampled arrival.
The 2024 movie-end observation is counterfactual. Contact uses all 30 min.
Use --rescore to read the saved trajectories without solving again.

Each saved archive contains paired XY tip positions (µm relative to the
source), time in s, group, dose (µM in pipette), soma radius (µm), seed
and motor settings. Speeds are in µm/min. The pairwise agreement columns
compare distinct cells in contact at each of 360 post-initial samples.
contact_iou is the intersection over union of positive cell-time samples.
Position error percentiles instead use all 48 arms at all those samples.
For each solver the physical columns repeat across the four observations.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

from kinematics_replay import (factors, correlated, field, params, Integrated, focal,
                               positions, SCALE, TIME, projected_params, simulate_morpho,
                               morpho, sr, simulate)
from directed_limits_motion import bounded, PRIMARY
from hierarchy_analysis import validate, contacts
from exposure_observer import observe as prior
import numpy as np

OUT = Path(__file__).resolve().parents[1]/"results/directed_limits"
CHECKS = ((40, 1000), (40, 3000), (40, 10000), (60, 100), (60, 10000))


def bdf(group, case, radius, dose):
    seed = 70000+group
    a, b, c = factors(group, 1)
    expr = a*b*c
    mo = projected_params(w_rep=2., allow_transitions=False, tnf_on=False,
                          init_expr=(expr, .05, 1.), tau_expr=np.inf)
    mp = params("adapted")
    source = field(Integrated(mp, mo, seed, tau=30.), dose, SCALE)
    with bounded(morpho, seed, case, paired_cells=8), \
         correlated(morpho, seed, case.motor.memory, paired_cells=8):
        data = simulate_morpho(n_cells=8, T=1800., dt=5., seed=seed, mp=mp, mo=mo,
                               field=source, tp=focal.TISSUE, initial_soma=positions(radius),
                               save_every=5., field_every=1800., fast_jacobian=True)
    np.testing.assert_array_equal(data["t"], TIME)
    for key, target in (("soma", positions(radius)), ("e12", expr)):
        np.testing.assert_allclose(data[key], np.broadcast_to(target, data[key].shape),
                                   atol=1e-12, rtol=0.)
    return data["tips"]-focal.CENTER


def fast(group, case, radius, dose):
    # simulate() installs correlated() inside this wrapper.
    with bounded(sr, 70000+group, case, paired_cells=8):
        tips, = simulate(group, dose, SCALE, case.motor.memory, (radius,))
    return tips


def observe(tips, year, rule, group):
    """Select inward responders at the specified endpoint, per slice or cell."""
    dt, limit = {2019:(30, 1200), 2024:(20, 1800)}[year]
    if rule not in ("movie", "stop"):
        raise ValueError("Unknown tracking rule")
    xy = tips[:limit//5+1:dt//5]
    r = np.linalg.norm(xy, axis=-1)
    contact = r <= 2.
    arrived = contact.any(axis=0)
    last = np.full_like(arrived, len(xy)-1, dtype=int)
    if rule == "stop":
        last[arrived] = contact.argmax(axis=0)[arrived]
    end = (last, *np.indices(last.shape))
    progress = r[0]-r[end]
    valid = (r[0] > 2.) & (progress > 0.) & (last > 0)
    # Pool inward tips within each 2019 movie. In 2024 first form one
    # average per qualifying cell, then weight the qualifying cells equally.
    units = valid.reshape(-1, 48 if year == 2019 else 6)
    qualified = np.flatnonzero(units.sum(axis=1) >= 3)
    eligible = len(qualified)/len(units)
    duration = dt*last/60.
    step = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    path = (step*(np.arange(len(step))[:, None, None] < last)).sum(0)

    def avg(vals):
        if not eligible:
            return np.nan
        x = vals.reshape(units.shape)
        return float(np.mean([x[i, units[i]].mean() for i in qualified]))

    minutes = np.maximum(duration, dt/60.)
    result = dict(year=year, rule=rule, eligible=eligible, n_selected=int(units[qualified].sum()),
                  path=avg(path/minutes), radial=avg(progress/minutes), minutes=avg(duration),
                  hit=avg(arrived))
    # The earlier observer unconditionally stops at arrival in 2024.
    if year == 2019 or rule == "stop":
        ref = prior(tips, year, "stop" if rule == "stop" else "primary", group)
        for k in ("eligible", "path", "radial", "minutes", "hit"):
            np.testing.assert_allclose(result[k], ref[k], atol=1e-10, rtol=0., err_msg=k)
    return result


def physical(tips, radius, cap):
    """All 17,280 two-dimensional steps, including nonresponders and late frames."""
    validate(tips, radius)
    speed = np.linalg.norm(np.diff(tips, axis=0), axis=-1)*12.
    if not np.isfinite(cap) or cap <= 0. or speed.max() > cap+1e-8:
        raise ValueError(f"Tip speed {speed.max():.10g} exceeds cap {cap}")
    counts = (np.linalg.norm(tips, axis=-1).min(axis=2) <= 2.).sum(axis=1)
    summary, cells = contacts(tips)
    return dict(cap=cap, max5=speed.max(), mean5=speed.mean(), frac_capped=(speed >= cap-1e-8).mean(),
                peak=int(counts.max()), end=int(counts[-1]), **summary,
                ever=np.mean([c["ever"] for c in cells]),
                capped_min=np.mean([c["capped_min"] for c in cells]))


def overlap(bdf_tips, fast_tips):
    """Compare matched arm indices, irrespective of selection for the speed estimate."""
    np.testing.assert_allclose(bdf_tips[0], fast_tips[0], rtol=0., atol=1e-10)
    delta = np.linalg.norm(bdf_tips[1:]-fast_tips[1:], axis=-1)
    a, b = (np.linalg.norm(x[1:], axis=-1).min(axis=2) <= 2. for x in (bdf_tips, fast_tips))
    union = (a | b).sum()
    return dict(rms_um=np.sqrt(np.mean(delta**2)), median_um=np.median(delta),
                p95_um=np.percentile(delta, 95), contact_agreement=(a==b).mean(),
                late_agreement=(a[-120:]==b[-120:]).mean(),
                contact_iou=(a & b).sum()/union if union else np.nan)


def replay(job):
    group, name, radius, dose, rescore = job
    case = PRIMARY[name]
    file = OUT/f"replay_{group}_{name}_{radius}_{dose}.npz"
    meta = dict(group=group, case=name, radius=radius, dose=dose, seed=70000+group, scale=SCALE)
    if rescore:
        with np.load(file, allow_pickle=False) as z:
            for key, val in dict(**meta, t=TIME, settings=repr(case)).items():
                np.testing.assert_array_equal(z[key], val)
            tracks = {s:z[s] for s in ("fast", "bdf")}
    else:
        tracks = {s.__name__:s(group, case, radius, dose) for s in (fast, bdf)}
        np.savez_compressed(file, **meta, t=TIME, settings=repr(case), **tracks)
    paired = overlap(tracks["bdf"], tracks["fast"])
    rows = []
    for solver, tips in tracks.items():
        state = physical(tips, radius, case.cap)
        for year in (2019, 2024):
            for rule in ("movie", "stop"):
                obs = observe(tips, year, rule, group)
                rows.append(dict(**meta, solver=solver, **obs, **state, **paired))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--groups", type=int, nargs="+", default=[209])
    p.add_argument("--cases", choices=PRIMARY, nargs="+", default=list(PRIMARY))
    p.add_argument("--rescore", action="store_true")
    args = p.parse_args()
    jobs = [(g, name, r, dose, args.rescore) for g in args.groups
            for r, dose in CHECKS for name in args.cases]
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job, results in zip(jobs, pool.map(replay, jobs), strict=True):
            rows.extend(results)
            with (OUT/"replay.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            print(job[:4], [(r["solver"], r["path"], r["late"], r["max5"])
                             for r in results if r["year"]==2019 and r["rule"]=="stop"], flush=True)


if __name__ == "__main__":
    main()

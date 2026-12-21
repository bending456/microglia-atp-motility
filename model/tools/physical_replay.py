"""Paired group replays and archived physical readouts of focal tip motion.

Run from model/ with MORPHO_KERNEL pointing to the hierarchy library.
Every job saves the BDF and accelerated XY positions relative to the source,
as well as the local radial field, for independent scoring with --rescore.
Lengths in µm, time in seconds unless labeled minutes, speed in µm/min.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from pathlib import Path

from kinematics_replay import (factors, correlated, field, params, Integrated, focal,
                               positions, SCALE, TIME, projected_params, simulate_morpho,
                               morpho, sr, simulate)
from directed_limits_replay import CHECKS, observe, overlap, physical
from directed_limits_observer import observe as panel_observe
from directed_limits_tails import steps, summarize
from exposure_field import profile
from turnover_field import Profile
from physical_motor import bounded, limits, PANEL, Reserve
from kinematics_motion import leader
from physical_stats import group_obs
import physical_replay_sensing as sensing
import numpy as np


OUT = Path(__file__).resolve().parents[1]/"results/physical_motion/replay"
STUDY = {"pause":209, "rise2":209, "pause14":209, "advance":225, "settle":225}


def checks(name):
    """Main dose series, long-range checks and final high-dose follow-up."""
    if name in ("advance", "settle"):
        return ((40, 10000),)
    return tuple((r, dose) for r, dose in CHECKS if name != "pause" or r == 40)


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
    # This helper installs the same correlated noise inside the motor context.
    with bounded(sr, 70000+group, case, paired_cells=8):
        tips, = simulate(group, dose, SCALE, case.motor.memory, (radius,))
    return tips


def paired(meta, case, mode):
    group, radius, dose = meta["group"], meta["radius"], meta["dose"]
    file = OUT/f"{meta['case']}_{group}_{radius}_{dose}.npz"
    settings = dict(**meta, time=TIME, settings=repr(case), atp_rel=params("adapted").atp_rel,
                    capacities=limits(meta["seed"], case, 8))
    if mode == "rescore" or (mode == "resume" and file.exists()):
        with np.load(file, allow_pickle=False) as z:
            for k, v in settings.items():
                np.testing.assert_array_equal(z[k], v)
            return ({s:z[s] for s in ("fast", "bdf")}, Profile(z["r"], z["a"], z["b"], {}))

    # At 60 µm soma radius plus 60 µm arm and 2.5 µm probe all sensing sites
    # are within 122.5 µm. Keep one extra interpolation shell and all step means.
    f = profile(dose, SCALE)
    use = f.radii <= 125.
    local = Profile(f.radii[use], f.atp[:360, use], f.adp[:360, use], {})
    tracks = {}
    for solver in (fast, bdf):
        with sensing.capture() as recorded:
            tips = solver(group, case, radius, dose)
        sensing.samples(tips, radius, local, recorded)
        tracks[solver.__name__] = tips
    np.savez_compressed(file, **settings, **tracks, r=local.radii, a=local.atp, b=local.adp)
    return tracks, local


def movement(tips, radius, cap):
    state = physical(tips, radius, cap)
    early = summarize([steps(tips)])
    v = np.linalg.norm(np.diff(tips, axis=0), axis=-1)*12.
    return dict(**state, speed5_p95=np.percentile(v, 95), speed5_p99=np.percentile(v, 99),
                **{f"speed5_over{k}":(v>k+1e-8).mean() for k in (4, 6, 8, 10)}, **early)


def capacity(tips, soma_atp, case, seed, ligand=None):
    """Test the lower, time-dependent capacity of each individual arm."""
    if soma_atp.shape != (360, 8):
        raise ValueError("Expected one pre-step ATP reading per soma")
    v = np.linalg.norm(np.diff(tips, axis=0), axis=-1)*12.
    fraction = soma_atp**2/(soma_atp**2+case.motor.half**2)
    basal = case.basal
    if isinstance(case, Reserve):
        if ligand is None or ligand.shape != (360, 8, 7):
            raise ValueError("Reserve requires per-step ligand at all compartment centers")
        smooth = ligand.copy()
        for i in range(1, len(smooth)):
            smooth[i] = smooth[i-1]+(-np.expm1(-5./30.))*(ligand[i]-smooth[i-1])
        focus = leader(smooth.reshape(-1, 7)).reshape(360, 8, 6)
        basal = np.where(focus, case.basal, case.follower)
    caps = limits(seed, case, 8)*(basal+(1.-basal)*fraction[..., None])
    if (v-caps).max() > 1e-8:
        raise ValueError("Individual ATP-dependent capacity exceeded")
    return dict(local_cap_min=caps.min(), local_cap_median=np.median(caps),
                local_cap_max=caps.max(), local_excess=(v-caps).max(),
                frac_at_local_cap=(v >= caps-1e-8).mean())


def observations(tips, group, cap):
    for year in (2019, 2024):
        for stop in (False, True):
            independent = observe(tips, year, "stop" if stop else "movie", group)
            observed = panel_observe(tips, year, stop, cap)
            if independent["n_selected"] != observed["responders"]:
                raise ValueError("Observer selection mismatch")
            for k in ("path", "radial", "eligible", "minutes", "hit"):
                np.testing.assert_allclose(independent[k], observed[k], atol=1e-10, rtol=0., err_msg=k)
            # Conditional on this one preparation. The across-preparation
            # component of the panel variance is absent here.
            sd = np.nan
            if independent["eligible"]:
                selected = group_obs(tips, year, stop)
                np.testing.assert_allclose(selected["mean"], independent["path"], atol=1e-10, rtol=0.)
                sd = np.sqrt(selected["var"])
            yield dict(**independent, sampling_sd=sd, **{k:observed[k] for k in
                       ("efficiency", "straight", "half_path", "half_eligible", "arrival_path",
                        "slow", "active_speed", "cosine", "over6", "over8", "over10")})


def replay(job):
    group, name, radius, dose, mode = job
    case = PANEL[name]
    meta = dict(group=group, case=name, radius=radius, dose=dose, seed=70000+group, scale=SCALE)
    tracks, local = paired(meta, case, mode)
    errors = overlap(tracks["bdf"], tracks["fast"])
    relative = params("adapted").atp_rel
    tables = dict(movement=[], observations=[], sensing=[])
    for solver, tips in tracks.items():
        ids = dict(**meta, solver=solver)
        values = sensing.samples(tips, radius, local)
        ligand = values[:, :, :7, 1]+relative*values[:, :, :7, 0]
        caps = capacity(tips, values[:, :, 0, 0], case, meta["seed"], ligand)
        tables["movement"].append(dict(**ids, **movement(tips, radius, case.cap), **caps, **errors))
        tables["observations"].extend(dict(**ids, **row) for row in observations(tips, group, case.cap))
        tables["sensing"].extend(dict(**ids, **row) for row in sensing.summarize(tips, values, relative))
    return tables


def write(tables):
    for table, rows in tables.items():
        with (OUT/f"{table}.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=(1, 2), default=2)
    p.add_argument("--groups", type=int, nargs="+", help="Override the study groups")
    p.add_argument("--cases", choices=PANEL, nargs="+", default=list(STUDY))
    p.add_argument("--archive-only", action="store_true", help="Leave combined CSVs to --rescore")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--rescore", dest="mode", action="store_const", const="rescore")
    action.add_argument("--resume", dest="mode", action="store_const", const="resume")
    args = p.parse_args()
    jobs = [(g, name, r, dose, args.mode) for name in args.cases
            for g in args.groups or [STUDY.get(name, 209)] for r, dose in checks(name)]
    if len(set(jobs)) != len(jobs):
        p.error("Repeated group or case")
    OUT.mkdir(exist_ok=True, parents=True)
    results = {}
    worker = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else nullcontext()
    with worker as pool:
        run = pool.map if pool is not None else map
        for job, tables in zip(jobs, run(replay, jobs), strict=True):
            for k, rows in tables.items():
                results.setdefault(k, []).extend(rows)
            print(job[:4], [(r["solver"], r["path"], r["radial"]) for r in tables["observations"]
                            if r["year"] == 2019 and r["rule"] == "stop"],
                  [r["late"] for r in tables["movement"]], flush=True)
    if not args.archive_only:
        write(results)


if __name__ == "__main__":
    main()

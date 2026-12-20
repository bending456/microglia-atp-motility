"""Group 209 BDF and fast solver replays for the two selected focal motors.

Run from model/ with MORPHO_KERNEL set to the hierarchy library.
The active-step statistics refer to all 48 tips over 30 min at 5 s cadence.
The 2019 and 2024 estimates apply the respective responder selection rules.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from exposure_focal import simulate, factors, correlated, field, sr, params
from hierarchy_focal import Integrated, focal, positions
from kinematics_archives import OUT, measure
from kinematics_motion import Motor, moving
from recruitment_focal import row
from run_receptor import projected_params, simulate_morpho
import morpho


CASES = {"surge": Motor(.85, .90, .35, 6.2, half=45.),
         "rest": Motor(.37, .02, 1., 1., half=35.)}
CHECKS = ((40, 1000), (40, 3000), (40, 10000), (60, 100), (60, 10000))
TIME = 5.*np.arange(361)
SCALE = 100


def bdf(group, radius, dose, case, trace):
    seed = 70000+group
    a, b, c = factors(group, 1)
    expr = a*b*c
    mo = projected_params(w_rep=2., allow_transitions=False, tnf_on=False,
                          init_expr=(expr, .05, 1.), tau_expr=np.inf)
    mp = params("adapted")
    source = field(Integrated(mp, mo, seed, tau=30.), dose, SCALE)
    with moving(morpho, seed, case, paired_cells=8, trace=trace), \
         correlated(morpho, seed, case.memory, paired_cells=8):
        data = simulate_morpho(n_cells=8, T=1800., dt=5., seed=seed, mp=mp, mo=mo,
                               field=source, tp=focal.TISSUE, initial_soma=positions(radius),
                               save_every=5., field_every=1800., fast_jacobian=True)
    np.testing.assert_array_equal(data["t"], TIME)
    for key, target in (("soma", positions(radius)), ("e12", expr)):
        np.testing.assert_allclose(data[key], np.broadcast_to(target, data[key].shape),
                                   atol=1e-12, rtol=0.)
    return data["tips"]-focal.CENTER


def fast(group, radius, dose, case, trace):
    # exposure_focal.simulate installs correlated() inside moving().
    with moving(sr, 70000+group, case, paired_cells=8, trace=trace):
        tips, = simulate(group, dose, SCALE, case.memory, (radius,))
    return tips


def summary(group, name, radius, dose, solver, tips, trace):
    params = row(group, name, dose, radius, tips)
    enabled = np.asarray(trace)
    if enabled.shape != (360, 8, 6) or enabled.dtype != np.bool_:
        raise ValueError("Invalid gate history")
    if np.any(np.abs(np.diff(tips, axis=0)[~enabled]) > 1e-9):
        raise ValueError("Disabled tip moved")
    counts = (np.linalg.norm(tips, axis=-1).min(axis=2) <= 2.).sum(axis=1)
    return dict(solver=solver, seed=70000+group, scale=SCALE, **vars(CASES[name]),
                peak=int(counts.max()), end=int(counts[-1]), enabled_fraction=enabled.mean(),
                **params, **measure(TIME, tips, .5, source="origin"))


def replay(job):
    group, name, radius, dose = job
    rows = []
    start = None
    for solver in (bdf, fast):
        trace = []
        tips = solver(group, radius, dose, CASES[name], trace)
        if start is None:
            start = tips[0].copy()
        np.testing.assert_allclose(tips[0], start, rtol=0., atol=1e-10)
        rows.append(summary(*job, solver.__name__, tips, trace))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--groups", type=int, nargs="+", default=[209])
    args = p.parse_args()
    jobs = [(g, name, r, dose) for g in args.groups for r, dose in CHECKS for name in CASES]
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for pair in pool.map(replay, jobs):
            rows.extend(pair)
            with (OUT/"replay.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            print(len(rows)//2, pair[0]["case"], pair[0]["radius"], pair[0]["dose"],
                  [(r["path2019"], r["path2024"], r["late"]) for r in pair], flush=True)


if __name__ == "__main__":
    main()

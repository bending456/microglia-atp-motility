"""Matched fixed-soma focal assays under continuous clearance constraints.

Coordinates in µm relative to the ATP source. Every 5 s, each block of eight
cells senses its own layout. Its bounded proposal passes through Clear before
the next chemical step. Random streams are paired across layouts and doses.
"""
import argparse
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import os
from zipfile import BadZipFile

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from hierarchy_focal import backend, factors, positions, Integrated, focal, RADII
from hierarchy_analysis import contacts, validate
from exposure_focal import correlated, field, params, kinetics, sr
from physical_motor import bounded, limits, PANEL
from physical_focal import save
from physical_replay import capacity, SCALE, TIME, morpho, projected_params

OUT = Path(__file__).resolve().parents[1]/"results/clear_motion/focal"
GROUPS = tuple(range(225, 233))
NAMES = ("advance", "settle")
DOSES = (100, 1000, 3000, 10000)


def setting(name):
    if name == "tuned":
        from clear_choice import TUNED
        return TUNED
    return PANEL[name]


def fast_signal(mp, mo, expr, dose):
    """Hierarchy kernel with expression multipliers and adapted receptor tables."""
    scale = 10. if dose > 1000 else 1.
    _, tab, w, rest, matrix = kinetics("adapted", scale)
    nominal = dict(sr.NOMINAL, k_pi3k=mp.k_pi3k)
    parameters = np.array([nominal[k] for k in sr.PARAMETER_ORDER])
    y = np.tile(rest, (len(expr), 1))
    advance = backend()

    def signal(length, smp):
        if advance(len(expr), parameters, tab, matrix, w, y, np.ascontiguousarray(length),
                   smp["A"]/scale, smp["B"]/scale, expr):
            raise FloatingPointError("Invalid signaling state")
        pip = np.maximum(y[:, 44:81:7], 0.)
        return pip/(pip+mo.K_a), np.zeros_like(pip)
    return signal


def bdf_signal(mp, mo, expr, dose):
    """Full morpho cell states with fixed expression and no phenotype changes."""
    mc = morpho.MorphoCells(morpho.load_default(mp), mo)
    n = len(expr)
    jac = mc.jacobian_sparsity(n)
    y = np.tile(mc.y_rest, (n, 1))
    loc = mc.loc_weights(np.zeros(n, dtype=int))
    ea, e4, tnfr = np.full(n, .05), np.ones(n), np.zeros(n)

    def signal(length, smp):
        nonlocal y
        w = length/length.sum(1, keepdims=True)
        a = smp["A"]
        eff = mo.w_soma_atp*a[:, 0]+(1-mo.w_soma_atp)*(w*a[:, 1:]).sum(1)
        args = (eff, a, smp["B"], smp["N"], expr, ea, e4, tnfr, loc)
        y = mc.advance(y, 5., args, jac, fast_jacobian=True)
        x = mc.comp(y)[:, 1:]
        pip = np.maximum(x[..., 5], 0.)
        r = np.maximum(x[..., 6]/mc.c_rest-1., 0.)
        return pip/(pip+mo.K_a), r/(r+mo.K_r)
    return signal


def offset(length, angle):
    return length[..., None]*np.stack((np.cos(angle), np.sin(angle)), axis=-1)


def simulate(group, name, dose, radii=RADII, solver="fast", *, geometry=None,
             floor=5., steps=360):
    if geometry is None:
        from clear_geometry import Clear
        geometry = Clear(8)
    seed, case = 70000+group, setting(name)
    mp = params("adapted")
    mo = projected_params(w_rep=2., allow_transitions=False, tnf_on=False, ell_min=floor,
                          tau_expr=np.inf)
    a, b, c = factors(group, 1)
    count, n = len(radii), 8*len(radii)
    expr = np.tile(a*b*c, count)
    signal = {"fast":fast_signal, "bdf":bdf_signal}[solver](mp, mo, expr, dose)
    initial, noise, *_ = sr.prepare(False, seed)
    soma = np.vstack([positions(r) for r in radii])
    raw = np.tile(initial[:, 3:9], (count, 1))
    phi = np.tile(initial[:, 9:], (count, 1))
    ell = geometry.start(soma, np.maximum(raw, floor), phi)
    l0, sd = np.array([[mo.ell0[0]]]), np.array([[mo.ell_sd[0]]])
    lmax, budget = mo.ell_max[0], mo.K*mo.ell0[0]*mo.Ltot_fac
    fields = [field(Integrated(mp, mo, seed, tau=30.), dose, SCALE) for _ in radii]
    tracks = np.empty((steps+1, n, 6, 2))
    changed = np.empty((steps, n, 6), dtype=bool)
    exposures = np.empty((steps, n, 7, 2))
    flags = []
    with bounded(sr, seed, case, paired_cells=8, trace=flags), \
         correlated(sr, seed, case.motor.memory, paired_cells=8):
        for i in range(steps+1):
            old = offset(ell, phi)
            tips = soma[:, None, :]+old
            tracks[i] = tips-focal.CENTER
            if i == steps:
                break
            pts = np.concatenate([soma[:, None], tips], axis=1).reshape(count, 56, 2)
            local = [f.sample_all(p, mp.atp_rel) for f, p in zip(fields, pts, strict=True)]
            smp = {k:np.vstack([x[k] for x in local]).reshape(n, 7) for k in local[0]}
            exposures[i] = np.stack([smp["A"], smp["B"]], axis=-1)
            sa, srp = signal(ell, smp)
            draws = np.tile(noise[i, :, :12], (count, 1))
            target, angle = sr.projected_step(ell, phi, sa, srp, smp, l0, sd, lmax,
                                              mo, mp, 5., draws[:, :6], draws[:, 6:])
            proposal = offset(target, angle)
            try:
                fixed, ell, phi = geometry.advance(soma, old, soma, target, angle, budget)
            except ValueError as error:
                raise ValueError(f"{solver} {group} {name}, dose {dose}, step {i}: {error}") from error
            if not np.array_equal(fixed, soma):
                raise ValueError("Focal soma moved")
            changed[i] = np.linalg.norm(offset(ell, phi)-proposal, axis=-1) > 1e-9

    def split(x):
        return x.reshape(len(x), count, 8, *x.shape[2:]).swapaxes(0, 1)
    return dict(tips=split(tracks), flags=split(np.asarray(flags)), changed=split(changed),
                exposures=split(exposures), raw=raw[:8], stats=geometry.stats())


def check_order(vectors):
    """Under sub-micrometre steps and a 5 µm floor, only near-parallel turns can swap arms."""
    i, j = np.triu_indices(6, 1)
    a, b = vectors[:, :, i], vectors[:, :, j]
    same_side = (a*b).sum(axis=-1) > 0.
    det = a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
    if (np.any((np.abs(det) < 1e-10) & same_side) or
            np.any((np.signbit(det[:-1]) != np.signbit(det[1:])) & same_side[:-1])):
        raise ValueError("Same-cell shafts changed angular order")


def controls(group, name, radius, dose, tips, flags, changed, readings, raw):
    validate(tips, radius)
    if flags.shape != (360, 8, 6) or flags.dtype != np.bool_:
        raise ValueError("Missing motor flags")
    case = setting(name)
    vectors = tips-(positions(radius)-focal.CENTER)[:, None]
    check_order(vectors)
    length = np.linalg.norm(vectors, axis=-1)
    if length.min() < 5.-1e-8:
        raise ValueError(f"Shaft shorter than 5 µm: {length.min()}")
    speed = np.linalg.norm(np.diff(tips, axis=0), axis=-1)*12.
    disabled = speed[~flags].max(initial=0.)
    if disabled > 1e-8:
        raise ValueError(f"Paused tip moved at {disabled} µm/min")
    ligand = readings[..., 1]+params("adapted").atp_rel*readings[..., 0]
    caps = capacity(tips, readings[:, :, 0, 0], case, 70000+group, ligand)
    counts = (np.linalg.norm(tips, axis=-1).min(axis=2) <= 2.).sum(axis=1)
    summary, cells = contacts(tips)
    return dict(group=group, name=name, dose=dose, radius=radius, vmax=speed.max(),
                excess=(speed-limits(70000+group, case, 8)).max(), **summary,
                peak=int(counts.max()), end=int(counts[-1]), ever=np.mean([c["ever"] for c in cells]),
                capped_min=np.mean([c["capped_min"] for c in cells]),
                min_length=length.min(), max_length=length.max(), max_total=length.sum(-1).max(),
                adjusted_initial=int((np.abs(length[0]-raw) > 1e-8).sum()),
                initial_mean=length[0].mean(), corrected_steps=int(changed.sum()),
                paused_steps=int((~flags).sum()), paused_vmax=disabled, **caps)


def metadata(group, name, radii):
    from clear_geometry import SOURCE
    case = setting(name)
    return dict(group=group, name=name, seed=70000+group, time=TIME, radii=radii,
                geometry_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                caps=limits(70000+group, case, 8), settings=repr(case),
                **{f"soma{r}":positions(r)-focal.CENTER for r in radii})


def collect(group, name, dose, radii, run, data, starts):
    rows = []
    for j, radius in enumerate(radii):
        tips, flags, changed, readings = (run[k][j] for k in ("tips", "flags", "changed", "exposures"))
        np.testing.assert_array_equal(tips[0], starts.setdefault(radius, tips[0].copy()))
        row = controls(group, name, radius, dose, tips, flags, changed, readings, run["raw"])
        rows.append(row)
        for prefix, value in (("t", tips), ("flags", flags), ("changed", changed)):
            data[f"{prefix}{dose}_{radius}"] = value
    return rows


def complete(root, group, name, radii=RADII, doses=DOSES):
    """Never skip a partial archive or one produced by a different kernel."""
    if not root.with_suffix(".npz").is_file() or not root.with_suffix(".csv").is_file():
        return False
    try:
        with np.load(root.with_suffix(".npz"), allow_pickle=False) as z:
            for key, val in metadata(group, name, radii).items():
                if key not in z or not np.array_equal(z[key], val):
                    return False
            return all(f"{prefix}{dose}_{r}" in z for r in radii for dose in doses
                       for prefix in ("t", "flags", "changed"))
    except (BadZipFile, EOFError, OSError, ValueError):
        return False


def batch(job, *, dest=OUT):
    group, name = job
    data = metadata(group, name, RADII)
    rows, stats, starts = [], [], {}
    for dose in DOSES:
        run = simulate(group, name, dose)
        rows.extend(collect(group, name, dose, RADII, run, data, starts))
        stats.append(dict(group=group, name=name, dose=dose, **run["stats"]))
    path = dest/f"{name}_{group}"
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path.with_suffix(".npz"), **data)
    save(path.with_suffix(".csv"), rows)
    save(dest/"geometry"/f"{name}_{group}.csv", stats)
    print(name, group, len(rows), "complete", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", type=int, nargs="+", default=GROUPS)
    p.add_argument("--names", choices=NAMES, nargs="+", default=NAMES)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(g, name) for g in args.groups for name in args.names]
    if args.resume:
        jobs = [(g, n) for g, n in jobs if not (complete(OUT/f"{n}_{g}", g, n) and
                                                (OUT/"geometry"/f"{n}_{g}.csv").exists())]
    worker = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else nullcontext()
    with worker as pool:
        list((pool.map if pool else map)(batch, jobs))


if __name__ == "__main__":
    main()

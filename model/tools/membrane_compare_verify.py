"""Audit one-hour matched comparisons, including independent permission-mask replay."""
import argparse
import csv
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from time import sleep
from zipfile import BadZipFile

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from clear_audit_kernel import compiled
import membrane_compare_run as run


ROOT = run.OUT.parent
STAGES = ("primary", "fresh", "grid", "speed")


def opened(path):
    """Read compressed files sequentially, avoiding seeks on streamed drives."""
    for attempt in range(3):
        try:
            return np.load(BytesIO(path.read_bytes()), allow_pickle=False)
        except (OSError, BadZipFile, ValueError) as exc:
            if attempt == 2:
                raise OSError(f"Failed to load {path}") from exc
            sleep(.5)


@lru_cache(maxsize=4)
def field(dose):
    src = ROOT / "priority60/fields" / f"field_{dose or 100}_100.npz"
    digest = sha256(src.read_bytes()).hexdigest()
    with opened(src) as z:
        grid, a, b = z["r"], z["a"], z["b"]
        if (z["dose"] != (dose or 100) or z["scale"] != 100 or z["max_err"] >= 1.e-8
                or not np.all(np.diff(grid) > 0.) or a.shape != (721, len(grid))
                or b.shape != a.shape or not np.isfinite(a+b).all() or min(a.min(), b.min()) < 0.):
            raise ValueError(src)
    if dose == 0:
        a.fill(0.)
        b.fill(0.)
    return digest, -1./grid, a[:720], b[:720]


@lru_cache(maxsize=3)
def starts(groups):
    expr, random = [], []
    for g in groups:
        a, b, c = run.p.f.factors(g, 1)
        expr.append(a*b*c)
        random.append(np.random.default_rng([984723, 70000+g]).random((720, 8, 6)))
    return np.concatenate(expr), np.concatenate(random, axis=1)


def permission(job, soma, tips, cfg):
    """Rebuild random activation and the optional priority exemption from saved coordinates."""
    case, dose, radius, groups = job
    _, grid, A, B = field(dose)
    control = cfg.motor.motor
    if control.requested or cfg.motor.basal != 1. or getattr(cfg.motor, "follower", 1.) != 1.:
        raise ValueError("Unexpected activation or capacity rule")
    x = -1./np.maximum(1., np.linalg.norm(soma, axis=-1))
    atp = np.array([np.interp(x, grid, a) for a in A])
    p = control.low+(control.high-control.low)*(atp**2/(atp**2+control.half**2))
    _, uniform = starts(groups)
    mask = np.empty_like(uniform, dtype=bool)
    jump = -np.expm1(-5./control.tau)
    mask[0] = uniform[0] < p[0, :, None]
    for i in range(1, 720):
        mask[i] = uniform[i] < (1.-jump)*mask[i-1]+jump*p[i, :, None]
    if case.endswith("_on") and dose:
        cue = np.empty((len(soma), 7))
        dist = -1./np.maximum(1., np.linalg.norm(tips[:-1], axis=-1))
        jump = -np.expm1(-5./30.)
        for i in range(720):
            r = np.column_stack((x, dist[i]))
            ligand = np.interp(r, grid, B[i])+.01*np.interp(r, grid, A[i])
            if i == 0:
                cue[:] = ligand
            else:
                cue += jump*(ligand-cue)
            best = cue[:, 1:] == cue.max(axis=1, keepdims=True)
            mask[i] |= best & (cue[:, 1:] > cue[:, :1]) & (best.sum(1, keepdims=True) == 1)
    return mask


@lru_cache(maxsize=2)
def archive(path):
    with opened(path) as z:
        return tuple(z[k] for k in ("groups", "radii", "tips", "enabled"))


def historical(job, check, tips, enabled):
    """Compare only the original groups and radii included in each archive."""
    case, dose, radius, groups = job
    sources = []
    if case.startswith("original_") and groups[0] == 245:
        sources.append(ROOT/"priority60/tracks"/f"pause11_{case[9:]}_{dose}.npz")
    if case.startswith("fit_") and groups[0] == 245:
        key = run.FITS[case[4:]]["key"]
        sources.append(ROOT/"leader_refit/tracks"/f"{key}_{dose}.npz")
        if 253 in groups:
            sources.append(ROOT/"leader_refit/diagnostic_tracks"/f"{key}_253.npz")
    if case == "equal_off":
        base = ROOT/"emergence"
        if groups[0] == 501:
            sources.append(base/"replication/runs/fresh_full.npz")
        elif radius == 60:
            prefix = "hour" if dose else "zero"
            sources.append(base/"runs"/f"{prefix}_{dose}_full.npz")
        elif radius == 40 and dose in (1000, 10000):
            sources.append(base/"runs"/f"shorter_{dose}_full.npz")
    delta, checked, affected, permission_changes = 0., 0, 0, 0
    hit_change, time_change, joint_change = 0, 0, 0
    first, discrete = [], np.zeros(5, dtype=int)
    def events(x):
        hit = (np.linalg.norm(x, axis=-1) <= 2.).any(-1)
        joint = hit.reshape(len(hit), -1, 8).all(2)
        return (hit.any(0), np.where(hit.any(0),hit.argmax(0),len(hit)-1),
                joint.any(0), np.where(joint.any(0),joint.argmax(0),len(hit)-1))
    for src in sources:
        if case == "equal_off":
            with opened(src) as z:
                before = json.loads(z["meta"].item())
                check(before["dose"] == dose and before["radius"] == radius, "archive input")
                check(tuple(z["groups"][:len(groups)]) == groups, "archive group IDs")
                xyz, flags = z["tips"][:, :len(groups)*8], z["enabled"][:, :len(groups)*8]
            span = slice(None)
        else:
            ids, radii, raw, active = archive(src)
            offset = groups.index(int(ids[0]))
            check(tuple(ids) == groups[offset:offset+len(ids)], "archive group IDs")
            span = slice(8*offset, 8*(offset+len(ids)))
            idx = slice(list(radii).index(radius), None, len(radii))
            xyz = raw[idx].swapaxes(0, 1).reshape(721, -1, 6, 2)
            flags = active[idx].swapaxes(0, 1).reshape(720, -1, 6)
        live = tips[:len(xyz), span]
        permission_changes += np.count_nonzero(flags != enabled[:len(flags), span])
        check(np.isfinite(xyz).all() and np.array_equal(live[0], xyz[0]),
              f"{src.name} finite coordinates and matched starts")
        errors = abs(live-xyz).max(axis=(2,3))
        affected += np.count_nonzero(errors.max(0)>1.e-8)
        if errors.max() > 1.e-8:
            from emergence_metrics import score
            ring = run.p.f.positions(radius)-run.p.f.focal.CENTER
            soma = np.tile(ring,(xyz.shape[1]//8,1))
            first.append(int((errors.max(1)>1.e-8).argmax())*5)
            here, then = events(live), events(xyz)
            discrete[:4] += [np.count_nonzero(a != b) for a,b in zip(here, then)]
            hit_change += int(here[0].sum()) - int(then[0].sum())
            time_change += int(here[1].sum()) - int(then[1].sum())
            joint_change += int(here[2].sum()) - int(then[2].sum())
            discrete[4] += np.count_nonzero(score(live,soma)["leader"] != score(xyz,soma)["leader"])
        delta, checked = max(delta, errors.max()), checked+xyz.shape[1]
    return dict(archive="|".join(p.name for p in sources), archive_cells=checked,
                archive_minutes=len(flags)/12 if sources else "", archive_max_um=delta if sources else "",
                archive_cells_different=affected, archive_first_diff_s=min(first) if first else "",
                archive_mask_diff=permission_changes, hit_diff=discrete[0], time_diff=discrete[1],
                joint_diff=discrete[2], joint_time_diff=discrete[3], leader_diff=discrete[4],
                hits_minus_archive=hit_change if sources else "",
                joint_minus_archive=joint_change if sources else "",
                rmst_minus_archive_min=time_change/(12.*checked) if sources else "")


def verify(job, audit, paired, code):
    key = run.label(job)
    case, dose, radius, groups = job
    def check(condition, reason):
        if not condition:
            raise ValueError(f"{key} failed {reason}")
    cfg, legacy, priority = run.spec_for(case)
    digest = field(dose)[0]
    expected = dict(case=case, dose=dose, radius=radius, groups=list(groups), legacy=legacy,
        priority=priority, motor=asdict(cfg), membrane=None if legacy else asdict(run.er.BASE),
        version=code, field_sha256=digest)
    n = 8*len(groups)
    shapes = dict(tips=(721,n,6,2), soma=(n,2), expr=(n,), caps=(n,6),
                  enabled=(720,n,6), gate=(720,n))
    if not legacy:
        shapes["mass_error"] = ()
    with opened(run.OUT/"runs"/(key+".npz")) as z:
        check(json.loads(str(z["meta"])) == expected, "settings, group order, field or version")
        data = {k:z[k] for k in shapes}
    for k, shape in shapes.items():
        check(data[k].shape == shape and np.isfinite(data[k]).all(), f"{k} shape or finiteness")
    tips, soma, enabled, caps = [data[k] for k in ("tips","soma","enabled","caps")]
    mass = float(data["mass_error"]) if not legacy else None
    check(legacy or 0. <= mass <= 1.e-8, "maximum recorded mass error")
    check(data["gate"].min() >= -1.e-10 and data["gate"].max() <= 1., "gate bounds")
    check(np.array_equal(data["expr"], starts(groups)[0]), "seeded expression")
    check(np.array_equal(caps, np.vstack([run.p.f.limits(70000+g, cfg.motor, 8) for g in groups])),
          "seeded capacities")
    check(np.all((caps > 0.) & (caps <= 10.)) and (case != "equal_off" or np.all(caps == 6.)),
          "capacity bounds")
    check(enabled.dtype == np.bool_ and np.array_equal(enabled, permission(job, soma, tips, cfg)),
          "random pause or priority mask")
    theta = np.arange(8)*np.pi/4
    ring = radius*np.column_stack((np.cos(theta), np.sin(theta)))
    check(np.allclose(soma, np.tile(ring, (len(groups),1)), atol=1.e-10, rtol=0.), "soma ring")
    length = np.linalg.norm(tips-soma[:,None], axis=-1)
    total = length.sum(-1).max()
    check(length.max() <= 60.+1.e-7 and total <= 240.+1.e-7, "length bounds")
    speed = np.linalg.norm(np.diff(tips, axis=0), axis=-1)*12.
    excess = np.maximum(speed-caps, 0.).max()
    paused = speed[~enabled].max(initial=0.)
    check(excess <= 1.e-7 and paused <= 1.e-7, "motion during pause or cap violation")
    shortest = np.inf
    for i, group in enumerate(groups):
        ix = slice(8*i, 8*i+8)
        baseline = sha256(tips[0, ix].tobytes()+soma[ix].tobytes()).digest()
        check(paired.setdefault((group, radius), baseline) == baseline, f"starting layout {group}")
        out = audit(soma[ix], tips[:, ix])
        shortest = min(shortest, out["shortest_um"])
        check(not any(v for k,v in out.items() if k.endswith(("_initial","_frames","_intervals","_between"))),
              f"swept geometry in {group}")
    reference = historical(job, check, tips, enabled)
    status = "pass"
    if reference["archive_cells_different"] or reference["archive_mask_diff"]:
        status = "archive_difference"
        print(key, reference, flush=True)
    return dict(key=key, status=status, groups=len(groups), cells=n, field_sha256=digest,
                shortest_um=shortest, longest_um=length.max(), max_total_um=total,
                geometry_violations=0, max_speed=speed.max(), cap_excess=excess,
                paused_speed=paused, mask_mismatches=0, mass_error=mass,
                **reference)


def main(partial=False, strict_archive=False):
    design = [j for s in STAGES for j in run.design(s)]
    present = {f.stem for f in (run.OUT/"runs").glob("*.npz")}
    jobs = [j for j in design if run.label(j) in present]
    if not jobs or (not partial and len(jobs) != len(design)):
        raise ValueError(f"Found {len(jobs)} of {len(design)} requested runs")
    paired, code = {}, run.version()
    # Adjacent radii share an archive, so even the largest histories need only a two-entry cache.
    with compiled() as audit:
        rows = [verify(j, audit, paired, code) for j in sorted(jobs, key=lambda x:(x[1],x[0],x[2]))]
    with (run.OUT/"audit.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    checked = [r for r in rows if r["archive_cells"]]
    divergences = sum(r["status"] != "pass" for r in rows)
    print(f"{len(rows)}/{len(design)} geometry and input checks passed, {len(checked)} archived comparisons, "
          f"{divergences} with differences, "
          f"max coordinate error {max((r['archive_max_um'] for r in checked), default=0):.4g} µm, "
          f"max mass error {max(r['mass_error'] or 0 for r in rows):.4g}")
    if strict_archive and divergences:
        raise SystemExit("Archive differences recorded in audit.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="audit only completed jobs")
    parser.add_argument("--strict-archive", action="store_true",
                        help="return nonzero on any archived mask or coordinate difference over 1e-8 µm")
    main(**vars(parser.parse_args()))

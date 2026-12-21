"""Independently replay the activation probabilities and audit P2Y12 feedback runs.

All time points are checked for the activation rule, random mask, speed and
geometry. One cell per preparation also replays the first minute of chemistry
on its recorded trajectory with the existing receptor solver.
"""
import argparse
import csv
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from clear_audit_kernel import compiled
from membrane_compare_verify import ROOT, field, opened, permission, starts
import membrane_compare_run as comparison
from emergence_signal import MovingMembrane
import p2feedback as study


OUT = ROOT/"p2feedback"
P = comparison.p
# Deliberately independent of the simulation's case table.
HILL = {"local": (.02, 2), "equal": (.02, 2), "pooled": (.02, 2),
        "weak": (.04, 2), "strong": (.01, 4), "pip_only": (.25, 2)}


@lru_cache(maxsize=1)
def versions():
    source = Path(study.__file__).read_bytes().replace(b"\r\n", b"\n")
    return comparison.version(), sha256(source).hexdigest()


@lru_cache(maxsize=256)
def start(group, radius):
    """Re-create seeded lengths and angles, with the usual initial collision trimming."""
    positions = P.f.positions(radius)
    rng = np.random.default_rng(70000+group)
    ell = np.maximum(25.+3.*rng.standard_normal((8, 6)), 5.)
    phi = rng.uniform(0., 2*np.pi, (8, 1))+2*np.pi*np.arange(6)/6+.3*rng.standard_normal((8, 6))
    ell = P.Clear(8).start(positions, ell, phi)
    return positions-P.f.focal.CENTER, positions[:, None]+P.f.offset(ell, phi)-P.f.focal.CENTER


def permission_replay(target, groups):
    """An active arm stays persistent with relaxation time 30 s. No ranking or exemption."""
    _, draw = starts(groups)
    jump = -np.expm1(-5./30.)
    mask = np.empty_like(target, dtype=bool)
    mask[0] = draw[0] < target[0]
    for i in range(1, len(target)):
        mask[i] = draw[i] < (1.-jump)*mask[i-1]+jump*target[i]
    return mask


def independence_tests():
    """Change which tip has the largest input while holding five tip states fixed.

    This also checks ties and permuted labels. The pooled control intentionally
    shares a response among all six arms and is checked separately.
    """
    p0 = np.full((3, 1), .33)
    occ = np.tile([.20, .23, .23, .215, .21, .18, .17], (3, 1))
    pip = np.tile([.23, .34, .34, .25, .17, .12, .10], (3, 1))
    occ[:, 1] = [.21, .23, .29]
    pip[:, 1] = [.11, .34, .70]
    swap = np.array([4, 3, 5, 2, 0, 1])
    sites = np.r_[0, 1+swap]
    for case in (*HILL, "membrane_off"):
        target, _ = study.activity(case, p0, occ, pip)
        permuted, _ = study.activity(case, p0, occ[:, sites], pip[:, sites])
        np.testing.assert_allclose(permuted, target[:, swap], atol=1.e-14, rtol=0.)
        np.testing.assert_equal(target[1, 0], target[1, 1])
        if case == "pooled":
            np.testing.assert_equal(np.ptp(target, axis=1), np.zeros(3))
        elif case == "membrane_off":
            np.testing.assert_equal(target, np.repeat(p0, 6, axis=1))
        else:
            np.testing.assert_equal(np.ptp(target[:, 1:], axis=0), np.zeros(5))
            if not np.all(np.diff(target[:, 0]) > 0.):
                raise ValueError(f"{case} must still respond to its own changing input")


def feedback(job, data, check):
    """Reconstruct every target directly from soma ATP and the archived surface states."""
    case, dose, radius, groups, mode = job
    _, grid, a, _ = field(dose)
    occ, pip, drive, target = (data[k] for k in ("occ", "pip", "drive", "target"))
    for name, v in zip(("occ", "pip", "drive", "target"), (occ, pip, drive, target)):
        check(v.dtype == np.float64 and v.min() >= -1.e-12 and v.max() <= 1.+1.e-12,
              name+" range and precision")
    if mode == "zero":
        atp = np.zeros((len(target), 1, 1))
    elif mode == "uniform":
        atp = np.array([np.interp(-1./radius, grid, row) for row in a[:len(target)]])[:, None, None]
    else:
        x = -1./np.linalg.norm(data["soma"], axis=-1)
        atp = np.array([np.interp(x, grid, row) for row in a[:len(target)]])[:, :, None]
    base = .57+(.24-.57)*(atp**2/(atp**2+28.**2))
    tip_pip = pip[:, :, 1:]
    local = np.maximum(0., occ[:, :, 1:]-occ[:, :, :1])*(tip_pip/(tip_pip+.10))
    expected = tip_pip if case == "pip_only" else local
    if case == "membrane_off":
        hill = np.zeros_like(expected)
    else:
        half, power = HILL[case]
        u = expected**power
        hill = u/(u+half**power)
        if case == "pooled":
            hill = hill.mean(-1, keepdims=True)
    predicted = base+(1.-base)*hill
    derror = float(np.max(abs(drive-expected)))
    perror = float(np.max(abs(target-predicted)))
    check(derror < 1.e-12, f"drive error {derror}")
    check(perror < 1.e-12, f"activation probability error {perror}")
    # Compare the stored mask with independent seeded draws. No selected arm
    # may bypass the process, even when its local signal is highest.
    mask = permission_replay(target, groups)
    check(np.array_equal(mask, data["enabled"]), "nonlocal activation or persistence mismatch")
    return derror, perror


def chemistry_prefix(job, data):
    """Reconstruct ligand histories from saved positions using inverse-radius interpolation."""
    case, dose, radius, groups, mode = job
    _, grid, A, B = field(dose)
    soma = data["soma"][::8]
    tips = data["tips"][:12, ::8]
    lengths = np.linalg.norm(tips-soma[:,None], axis=-1)
    mp = P.f.params("adapted")
    mo = P.f.projected_params(w_rep=2., allow_transitions=False, tnf_on=False,
                              ell_min=5., tau_expr=np.inf)
    signal = MovingMembrane(mp, mo, data["expr"][::8], lengths[0], dose)
    error = 0.
    for i, (ends, length) in enumerate(zip(tips, lengths)):
        def read(pts):
            r = np.linalg.norm(pts, axis=-1)
            if mode == "zero":
                return np.zeros_like(r), np.zeros_like(r)
            if mode == "uniform":
                r.fill(radius)
            inv = -1./np.maximum(r, 1.)
            return np.interp(inv, grid, A[i]), np.interp(inv, grid, B[i])
        def shaft(fractions):
            direction = (ends-soma[:, None])/length[:, :, None]
            points = soma[:,None,None]+direction[:,:,None]*(5.+(length-5.)[:,:,None]*fractions)[...,None]
            return read(points)
        a, b = read(np.concatenate((soma[:, None], ends), axis=1))
        signal(length, dict(A=a, B=b), shaft)
        states = signal.pop[:, ::signal.cfg.bins, :2]
        occ = states[:, :, 1]/states.sum(-1)
        pip = signal.y[:, 37:81:7]
        error = max(error, abs(occ-data["occ"][i, ::8]).max(),
                    abs(pip-data["pip"][i, ::8]).max())
    return error


def verify(job, audit, paired):
    case, dose, radius, groups, mode = job
    groups = tuple(groups)
    key = study.label(job)
    def check(ok, reason):
        if not ok:
            raise ValueError(f"{key} failed {reason}")
    check(len(set(groups)) == len(groups) and len(groups) > 0, "group IDs")
    check(mode in ("zero", "uniform", "focal"), "mode")
    check(case in HILL or case in ("original_on", "membrane_off"), "case")
    n, steps = 8*len(groups), 720 if mode == "focal" else 120
    priority = case == "original_on"
    cfg = P.setting("pause11", "on" if priority else "off")
    shape = dict(tips=(steps+1,n,6,2), soma=(n,2), expr=(n,), caps=(n,6), enabled=(steps,n,6))
    if not priority:
        shape.update(mass_error=(), target=(steps,n,6), drive=(steps,n,6),
                     occ=(steps,n,7), pip=(steps,n,7))
    digest = field(dose)[0]
    version, feedback_hash = versions()
    with opened(OUT/"runs"/(key+".npz")) as z:
        meta = json.loads(str(z["meta"]))
        expected = dict(case=case, dose=dose, radius=radius, groups=list(groups), mode=mode,
                        legacy=priority, priority=priority, motor=asdict(cfg),
                        membrane=None if priority else asdict(comparison.er.BASE),
                        version=version, field_sha256=digest, feedback_sha256=feedback_hash,
                        feedback=None if priority else list(HILL.get(case, (.02, 2))),
                        equal_caps=case=="equal")
        check(meta == expected, "design, source hashes or group order")
        data = {k:z[k] for k in shape}
    for k, spec in shape.items():
        check(data[k].shape == spec and np.isfinite(data[k]).all(), k+" shape and finiteness")
    soma, tips, caps, enabled = (data[k] for k in ("soma", "tips", "caps", "enabled"))
    check(np.array_equal(data["expr"], starts(groups)[0]), "seeded expression")
    limits = np.vstack([P.f.limits(70000+g, cfg.motor, 8) for g in groups])
    if case == "equal":
        limits.fill(6.)
    check(np.array_equal(limits, caps) and caps.min()>0 and caps.max()<=10., "seeded capacity")
    check(enabled.dtype == np.bool_, "activation mask type")
    mass = derror = perror = chemical = None
    if priority:
        check(mode == "focal" and np.array_equal(
            permission((case, dose, radius, groups), soma, tips, cfg), enabled), "priority mask")
    else:
        mass = float(data["mass_error"])
        check(0. <= mass <= 1.e-8, "receptor mass conservation")
        derror, perror = feedback(job, data, check)
        chemical = chemistry_prefix(job, data)
        check(chemical < 1.e-9, f"occupancy and PIP3 replay error {chemical}")
    length = np.linalg.norm(tips-soma[:, None], axis=-1)
    total = length.sum(-1).max()
    check(length.min() >= 5.-1.e-7 and length.max() <= 60.+1.e-7 and total <= 240.+1.e-7,
          "length budget")
    speed = np.linalg.norm(np.diff(tips, axis=0), axis=-1)*12.
    excess = np.maximum(speed-caps, 0.).max()
    paused = speed[~enabled].max(initial=0.)
    check(excess <= 1.e-7 and paused <= 1.e-7, "motion during pause or cap violation")
    shortest = np.inf
    for j, group in enumerate(groups):
        section = slice(8*j, 8*j+8)
        s, t = start(group, radius)
        check(np.array_equal(soma[section], s) and np.allclose(tips[0, section], t, atol=1.e-10, rtol=0.),
              f"seeded start {group}")
        signature = sha256(soma[section].tobytes()+tips[0, section].tobytes()+
                           data["expr"][section].tobytes()).digest()
        check(paired.setdefault((group, radius), signature) == signature, f"paired layout {group}")
        result = audit(soma[section], tips[:, section])
        shortest = min(shortest, result["shortest_um"])
        check(not any(v for k,v in result.items() if k.endswith(("_initial","_frames","_intervals","_between"))),
              f"swept geometry in {group}")
    return dict(key=key, case=case, mode=mode, dose=dose, radius=radius,
                status="pass", first_group=groups[0], groups=len(groups), cells=n, steps=steps,
                field_sha256=digest, shortest_um=shortest, longest_um=length.max(),
                max_total_um=total, geometry_violations=0, max_speed=speed.max(),
                cap_excess=excess, paused_speed=paused, mask_mismatches=0, mass_error=mass,
                drive_error=derror, target_error=perror, chemistry_prefix_error=chemical)


def main(partial=False):
    independence_tests()
    design = {study.label(j):j for j in study.design()}
    saved = {path.stem for path in (OUT/"runs").glob("*.npz")}
    if not saved or (not partial and saved != set(design)):
        raise ValueError(f"Missing {sorted(set(design)-saved)}, unexpected {sorted(saved-set(design))}")
    paired = {}
    with compiled() as audit:
        rows = [verify(job, audit, paired) for key, job in design.items() if key in saved]
    with (OUT/"audit.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)}/{len(design)} passed, {len(paired)} group-radius pairs, "
          f"max mass error {max(r['mass_error'] or 0 for r in rows):.4g}, "
          f"max target error {max(r['target_error'] or 0 for r in rows):.4g}, "
          f"max chemistry error {max(r['chemistry_prefix_error'] or 0 for r in rows):.4g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="check completed files only")
    main(parser.parse_args().partial)

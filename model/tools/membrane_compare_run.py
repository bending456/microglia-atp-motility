"""Cross the original priority mechanism with the moving membrane on matched fields."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MORPHO_KERNEL", str(Path(os.getenv("LOCALAPPDATA", "."))/
                       "MicrogliaModels/validation-build/hierarchy.dll"))
import numpy as np
import emergence_motion as motor
import emergence_run as er
import kinematics_motion as km
import mech_design as md

p = motor.p
OUT = p.BASE.parent/"membrane_compare"
CORE = ("original_on", "original_off", "membrane_off", "membrane_on", "equal_off")
LOCKED = json.loads((p.BASE.parent/"leader_refit/locked.json").read_text(encoding="utf8"))
FITS = {s["family"]+"_"+s["mode"]:s for s in LOCKED["selected"]}
HIGH = ("fit_pause_on", "fit_pause_off", "fit_slow_off", "fit_spare_on", "fit_slow_on",
        "membrane_fit_pause_off", "membrane_fit_slow_off", "shared_off")
FIRST = tuple(range(245, 253))
LARGER = tuple(range(245, 261))
FRESH = tuple(range(501, 517))


def spec_for(case):
    if case not in CORE+HIGH:
        raise ValueError(case)
    legacy = case.startswith(("original_", "fit_"))
    on = case.endswith("_on")
    family = "pause"
    if "fit_" in case:
        q = FITS[case.split("fit_")[1]]
        family = q["family"]
    cfg = p.setting(family+"11", "on" if on else "off")
    if "fit_" in case:
        low = q["p"]
        high = low*(1.-q["k"]) if family == "pause" else low
        core = replace(cfg.motor.motor, low=low, high=high)
        cfg = replace(cfg, motor=replace(cfg.motor, motor=core),
                      strength=0. if family == "pause" else q["k"])
    if case == "equal_off":
        cfg = replace(cfg, motor=replace(cfg.motor, spread=0.))
    if case == "shared_off":
        # For a single protected tip, expected active slots are 1+5p.
        # Split this expectation evenly. No look-up of any other trajectory.
        c = cfg.motor.motor
        more = replace(c, low=(1.+5*c.low)/6., high=(1.+5*c.high)/6.)
        cfg = replace(cfg, motor=replace(cfg.motor, motor=more))
    if on != bool(cfg.motor.motor.priority) or on != isinstance(cfg.motor, p.pm.Focus):
        raise ValueError("Priority state inconsistent with the selected motor")
    if not on and (type(cfg.motor) is not p.pm.Profile or cfg.kind not in ("none","slow")):
        raise ValueError("Unexpected asymmetric motor")
    return cfg, legacy, on


def design(stage):
    if stage in ("primary", "fresh"):
        groups = LARGER if stage == "primary" else FRESH
        for case in CORE+HIGH:
            yield case, 10000, 60, groups
    elif stage == "grid":
        for d in (10000, 1000, 3000, 100, 0):
            for r in (60, 40, 25, 50, 55):
                if (r==60 and d==10000) or (d==0 and r!=60):
                    continue
                for case in CORE:
                    yield case, d, r, FIRST
    elif stage == "speed":
        for d in (10000, 1000, 3000):
            for r in (40, 60):
                if r==60 and d==10000:
                    continue
                for case in HIGH:
                    yield case, d, r, FIRST
    else:
        raise ValueError(stage)


def label(job):
    case, dose, radius, groups = job
    return f"{case}_{dose}_{radius}_{groups[0]}"


def version():
    h = sha256(er.version().encode())
    for f in (Path(__file__), *(Path(__file__).with_name(n+".py") for n in
             ("physical_motor","priority60","mech_design","kinematics_motion",
              "clear_focal","mech_batch","clear_geometry"))):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def settings(job):
    case, dose, radius, groups = job
    spec, legacy, on = spec_for(case)
    field = p.BASE/"fields"/f"field_{dose or 100}_100.npz"
    return dict(case=case, dose=dose, radius=radius, groups=list(groups), legacy=legacy,
        priority=on, motor=asdict(spec), membrane=None if legacy else asdict(er.BASE),
        version=version(), field_sha256=sha256(field.read_bytes()).hexdigest())


def simulate(job):
    case, dose, radius, groups = job
    cfg, legacy, on = spec_for(case)
    signal = None
    def new_signal(mp, mo, expr, ell, concentration):
        nonlocal signal
        if legacy:
            original = p.f.fast_signal(mp, mo, expr, concentration)
            return lambda length, smp, shaft: original(length, smp)
        signal = er.MovingMembrane(mp, mo, expr, ell, concentration, er.BASE)
        return signal
    # The same driver wraps each existing motor. Make any accidental call
    # to the priority selector or reserved length fatal in all neutral runs.
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(motor, "_motor", return_value=cfg))
        if not on:
            for mod in (p, p.pm, km, md):
                ctx.enter_context(patch.object(mod, "leader", side_effect=AssertionError("priority")))
            ctx.enter_context(patch.object(p.pm, "reserve_growth", side_effect=AssertionError("reserve")))
        result = motor.simulate(new_signal, dose, groups, radius=radius, steps=720,
                                equal_caps=(case=="equal_off"))
    out = {key:result[key] for key in ("tips","soma","caps","expr","enabled")}
    out["gate"] = result["gate"].mean(-1)
    if signal is not None:
        out["mass_error"] = np.array(signal.mass_error)
    return out


def run(job):
    started = perf_counter()
    dest = OUT/"runs"/(label(job)+".npz")
    meta = json.dumps(settings(job), sort_keys=True)
    if dest.exists():
        with np.load(dest) as z:
            if str(z["meta"]) != meta:
                raise ValueError(f"Saved settings differ for {dest}")
        return
    arrays = simulate(job)
    with dest.with_suffix(".partial").open("wb") as stream:
        np.savez_compressed(stream, meta=meta, **arrays)
    dest.with_suffix(".partial").replace(dest)
    print(label(job), round(perf_counter()-started, 2), "s", flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=("primary","fresh","grid","speed"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    (OUT/"runs").mkdir(parents=True, exist_ok=True)
    er.library()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, [job for stage in dict.fromkeys(args.stages) for job in design(stage)]))

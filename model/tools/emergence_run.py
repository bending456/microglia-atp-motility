"""Run the fully coupled, arm-neutral experiments. All runs start from rest."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
from emergence_signal import Membrane, MovingMembrane, library
from emergence_motion import simulate
from emergence_summary import OUT

GROUPS = tuple(range(245, 261))
BASE = Membrane()
STILL = replace(BASE, D12=0., D4=0., capture=0., recycle12=0., recycle4=0.)
CASES = {
    "full": BASE,
    "static": replace(STILL, area_power=0.),
    "dilution": STILL,
    "no_diffusion": replace(BASE, D12=0., D4=0.),
    "no_retention": replace(BASE, capture=0.),
    "no_traffic": replace(BASE, recycle12=0., recycle4=0.),
    "fixed_area": replace(BASE, area_power=0.),
    "fixed_volume": replace(BASE, area_power=.5),
    "strong_capture": replace(BASE, capture=8.),
    "fast_traffic": replace(BASE, recycle12=1./120., recycle4=1./600.),
    "slow_diffusion": replace(BASE, D12=.002, D4=.005),
    "fast_diffusion": replace(BASE, D12=.05, D4=.036),
    "fine_mesh": replace(BASE, bins=19),
    "fine_time": replace(BASE, substeps=25),
}


def design(stage):
    def add(key, case, dose, mode="focal", steps=120, radius=60, **kw):
        return f"{key}_{dose}_{case}", dict(case=case, dose=dose, mode=mode, steps=steps,
            radius=radius, equal_caps=True, expected=False, ideal=False, deterministic=False) | kw
    if stage == "main":
        for dose in (1000, 10000, 100, 3000):
            for case in ("static", "full"):
                yield add("hour", case, dose, steps=720)
    elif stage == "controls":
        for case in ("static", "full"):
            yield add("zero", case, 0, "zero")
            for dose in (1000, 10000):
                yield add("bath", case, dose, "uniform")
                yield add("expected", case, dose, expected=True)
                yield add("regular", case, dose, ideal=True, deterministic=True)
                yield add("symmetric", case, dose, "uniform", ideal=True, deterministic=True)
                yield add("shorter", case, dose, radius=40)
                yield add("variable_caps", case, dose, equal_caps=False)
    elif stage == "mechanisms":
        for dose in (1000, 10000):
            for case in CASES:
                yield add("early", case, dose)
    else:
        raise ValueError(stage)


def version():
    h = sha256()
    for name in ("emergence_motion.py", "emergence_signal.py", "emergence_signal.c",
                 "sensitivity_kernels.c", "emergence_run.py"):
        h.update(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def run(job):
    key, meta = job
    start = perf_counter()
    cfg = CASES[meta["case"]]
    settings = dict(meta, dt=5., config=asdict(cfg), version=version(), groups=GROUPS)
    spec = json.dumps(settings, sort_keys=True)
    dest = OUT/"runs"/(key+".npz")
    if dest.exists():
        with np.load(dest, allow_pickle=False) as old:
            if str(old["meta"]) != spec:
                raise ValueError(f"Settings or code changed for {key}. Select a new output directory.")
        return
    signal = None
    def build(*args):
        nonlocal signal
        signal = MovingMembrane(*args, cfg=cfg)
        return signal
    result = simulate(build, groups=GROUPS, **{k:v for k,v in meta.items() if k != "case"})
    info = signal.diagnostics()
    # Positions remain double precision at the 5 s grid. The biochemical
    # snapshots are end-of-interval, immediately before the corresponding move.
    short = {}
    for k in ("density", "pool", "calcium", "gate", "atp", "adp"):
        v = (info if k in info else result)[k]
        short[k] = v[5::6].astype(np.float32)
    data = {k:result[k] for k in ("tips", "soma", "caps", "expr", "enabled")}
    if meta["ideal"] and meta["deterministic"] and meta["mode"] == "uniform":
        spread = np.ptp(np.linalg.norm(data["tips"]-data["soma"][:, None], axis=-1), axis=-1)
        if spread.max() > 1.e-8:
            raise ArithmeticError("Broken six-way symmetry")
    with dest.with_suffix(".partial").open("wb") as handle:
        np.savez_compressed(handle, meta=spec, groups=GROUPS, mass_error=info["mass_error"],
                            **data, **short)
    dest.with_suffix(".partial").replace(dest)
    print(key, round(perf_counter()-start, 1), "s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=["main", "controls", "mechanisms"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    (OUT/"runs").mkdir(parents=True, exist_ok=True)
    library()
    runs = [job for stage in dict.fromkeys(args.stages) for job in design(stage)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, runs))

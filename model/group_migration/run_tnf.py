"""Run the TNF simulations without importing plotting libraries in every worker."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import argparse
import dataclasses
import time
import numpy as np

from morpho import simulate_morpho, MorphParams
from tnf_scenarios import SCEN, TP, T, N, SEED, run_filename


def simulate(name, dest):
    mo = dataclasses.replace(MorphParams(), **SCEN[name])
    start = time.monotonic()
    print(f"Running {name}, T={T}, seed={SEED}", flush=True)
    result = simulate_morpho(n_cells=N, T=T, mo=mo, tp=TP, seed=SEED,
                             save_every=120., field_every=300., verbose=True)
    file = dest / run_filename(name)
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **result)
    tmp.replace(file)
    return f"{file.name} saved in {time.monotonic() - start:.1f} s"


def run_all(output_dir, workers=4):
    output_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(simulate, k, output_dir) for k in SCEN]
        for job in as_completed(jobs):
            print(job.result(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/tnf"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run_all(args.output_dir, args.workers)

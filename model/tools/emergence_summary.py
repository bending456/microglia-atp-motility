"""Score saved no-priority simulations and pair runs by experimental design.

Run from model/ with python -B tools/emergence_summary.py. An optional directory
argument selects another results directory containing runs/*.npz. The simulator
is never imported. Each preparation contains eight cells. Missing values are NA.
"""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from emergence_metrics import score


OUT = Path(__file__).resolve().parents[1] / "results" / "emergence"
SIZE = 8
DESIGN = ("dose", "mode", "radius", "steps", "dt", "equal_caps", "expected", "ideal",
          "deterministic")
COMMON = ("key", "case", *DESIGN)
MEANS = ("sustained", "any_sustained", "loose", "strict", "nearest_match", "toward",
         "progress_um", "max_gain_um", "margin_um", "share", "contact", "restricted_min")
PAIRED = (*COMMON, "reference", "reference_case", "n_preps", "n_cells", "gained", "lost",
          "metric", "mean_diff", "sd_diff", "ci_low", "ci_high")


@dataclass
class Run:
    info: dict
    groups: np.ndarray
    soma: np.ndarray
    initial: np.ndarray
    data: dict

    def matches(self, other):
        """Group ID, cell slot and all six initial arm slots must correspond."""
        return (all(self.info[k] == other.info[k] for k in DESIGN)
                and np.array_equal(self.groups, other.groups)
                and np.array_equal(self.soma, other.soma)
                and np.array_equal(self.initial, other.initial))


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["meta"].item())
        groups = archive["groups"]
        tips, soma = archive["tips"], archive["soma"]
    meta.setdefault("dt", 5.)
    info = {"key": path.stem, **{k: meta[k] for k in ("case", *DESIGN)}}
    if (groups.ndim != 1 or not len(groups) or groups.dtype.kind not in "iu"
            or len(np.unique(groups)) != len(groups)):
        raise ValueError(f"{path.name} needs one distinct integer ID per preparation")
    if tips.shape != (info["steps"]+1, SIZE*len(groups), 6, 2):
        raise ValueError(f"{path.name} has inconsistent steps, groups or arm dimensions")
    if info["mode"] not in ("focal", "zero", "uniform") or not info["dose"] >= 0.:
        raise ValueError(f"{path.name} has invalid exposure settings")
    values = score(tips, soma, info["dt"])
    if info["mode"] != "focal" or info["dose"] == 0:
        for k in ("nearest", "nearest_match", "progress_um", "toward", "contact", "restricted_min"):
            values[k] = np.full(len(soma), np.nan)
    # Sorting whole blocks supports identical preparations saved in a different order.
    order = np.argsort(groups)
    idx = (SIZE*order[:, None]+np.arange(SIZE)).ravel()
    return Run(info, groups[order], soma[idx], tips[0, idx], {k: v[idx] for k, v in values.items()})


def stats(data):
    """All unconditional means weight the eight-cell preparations equally.

    Conditional fractions pool eligible sustained leaders within the run.
    Counts of matchable leaders exclude ties for initial nearest arm.
    """
    valid = {k: v[np.isfinite(v)] for k, v in data.items()}
    n = len(data["sustained"])
    directed = len(valid["contact"]) != 0
    result = dict(n_preps=n//SIZE, n_cells=n, n_leaders=int(data["sustained"].sum()),
                  n_matchable=len(valid["nearest_match"]) if directed else np.nan,
                  n_toward=int(valid["toward"].sum()) if directed else np.nan,
                  n_contacts=int(valid["contact"].sum()) if directed else np.nan)
    for k in MEANS:
        result[k] = valid[k].mean() if valid[k].size else np.nan
    for k in ("margin_um", "progress_um"):
        result["median_"+k] = np.median(valid[k]) if valid[k].size else np.nan
    for arm in range(6):
        result[f"leader_{arm}"] = int((data["leader"] == arm).sum())
    return result


def paired(run, ref, draws=10000, seed=20261221):
    """Run minus reference. Resample whole paired preparations, never cells.

    gained and lost always count cells changing sustained-leadership status.
    The bootstrap estimates variability across simulated preparations only.
    """
    if run.info["case"] == ref.info["case"] or not run.matches(ref):
        return
    n = len(run.groups)
    a, b = run.data["sustained"], ref.data["sustained"]
    counts = dict(reference=ref.info["key"], reference_case=ref.info["case"],
                  n_preps=n, n_cells=SIZE*n, gained=int((a & ~b).sum()), lost=int((b & ~a).sum()))
    sample = np.random.default_rng(seed).integers(n, size=(draws, n))
    for metric in ("sustained", "margin_um", "restricted_min"):
        delta = run.data[metric].astype(float) - ref.data[metric]
        by_prep = delta.reshape(n, SIZE).mean(axis=1)
        sd = low = high = np.nan
        if n > 1 and np.isfinite(by_prep).all():
            sd = by_prep.std(ddof=1)
            low, high = np.percentile(by_prep[sample].mean(axis=1), [2.5, 97.5])
        yield dict(**run.info, **counts, metric=metric, mean_diff=by_prep.mean(),
                   sd_diff=sd, ci_low=low, ci_high=high)


def write(path, rows, fields=None):
    def value(v):
        if isinstance(v, (bool, np.bool_)):
            return int(v)
        if isinstance(v, (float, np.floating)):
            return f"{v:.12g}" if np.isfinite(v) else "NA"
        return v

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: value(v) for k, v in row.items()})


def analyze(folder=OUT):
    runs = [load(path) for path in sorted((folder/"runs").glob("*.npz"))]
    if not runs:
        raise FileNotFoundError(f"No runs/*.npz under {folder}")
    references = [r for r in runs if r.info["case"] in ("static", "full")]
    cells, preparations, summary, contrasts = [], [], [], []
    for run in runs:
        for g, group in enumerate(run.groups):
            block = {k: v[g*SIZE:(g+1)*SIZE] for k, v in run.data.items()}
            for i in range(SIZE):
                cells.append(dict(**run.info, group=group, cell=i+1,
                                  **{k: v[i] for k, v in block.items()}))
            preparations.append(dict(**run.info, group=group, **stats(block)))
        summary.append(dict(**run.info, **stats(run.data)))
        for ref in references:
            contrasts.extend(paired(run, ref))
    write(folder/"cells.csv", cells)
    write(folder/"preparations.csv", preparations)
    write(folder/"summary.csv", summary)
    write(folder/"paired.csv", contrasts, PAIRED)
    print(f"{len(runs)} runs, {len(preparations)} preparations, {len(cells)} cell records, "
          f"{len(contrasts)//3} directed comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    analyze(parser.parse_args().folder)

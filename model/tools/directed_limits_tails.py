"""Pool early inward intervals in the saved 40 µm ATP runs for comparison with CA1 figures."""
import argparse
from contextlib import nullcontext
import csv
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "results/directed_limits"
GROUPS = tuple(range(201, 217))
DOSES = (1000, 3000, 10000)
CASES = {"main": ("direct6",), "limits": ("direct4", "direct8", "direct10", "soft6", "soft8")}
THRESHOLDS = (4, 6, 8, 10)
TOL = 1.e-8  # µm/min, ignore numerical ties at a speed limit


def steps(tips):
    """Return all observed interval counts and the paired inward and XY speeds, in µm/min."""
    if tips.shape != (361, 8, 6, 2) or not np.isfinite(tips).all():
        raise ValueError("Expected finite XY tracks for eight cells with six tips at 5 s")
    xy = tips[:61:6]  # 0, 30, ..., 300 s
    r = np.linalg.norm(xy, axis=-1)
    # Keep the interval ending in first sampled contact. Each tip stops independently.
    valid = ~np.logical_or.accumulate(r[:-1] <= 2., axis=0)
    inward = (r[:-1] - r[1:]) * 2.
    chord = np.linalg.norm(np.diff(xy, axis=0), axis=-1) * 2.
    use = valid & (inward > TOL)
    return int(valid.sum()), int(use.any(axis=0).sum()), inward[use], chord[use]


def summarize(samples):
    """One vote per inward interval, regardless of which group or tip contributed it."""
    n, tips, radial, chord = zip(*samples)
    out = dict(groups=len(n), tips=48*len(n), contributing_tips=sum(tips),
               observed_steps=sum(n), inward_steps=sum(map(len, radial)))
    for label, values in (("radial", radial), ("chord", chord)):
        v = np.concatenate(values)
        out[f"{label}_median"] = np.median(v) if v.size else ""
        for threshold in THRESHOLDS:
            out[f"{label}_over{threshold}"] = np.mean(v > threshold + TOL) if v.size else ""
    return out


def collect(folder, groups=GROUPS, main_only=False):
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("Expected distinct groups")
    series = {}
    for group in groups:
        initial = None
        for prefix, cases in CASES.items():
            if main_only and prefix != "main":
                continue
            path = folder / f"{prefix}_{group}.npz"
            with np.load(path, allow_pickle=False) as archive:
                if archive["group"].item() != group:
                    raise ValueError(f"Incorrect group in {path}")
                for case in cases:
                    for dose in DOSES:
                        tips = archive[f"{case}_{dose}"]
                        sample = steps(tips)
                        if initial is None:
                            initial = tips[0].copy()
                        elif not np.array_equal(initial, tips[0]):
                            raise ValueError(f"Unpaired starting positions in {path}")
                        series.setdefault((case, dose), []).append(sample)
    return [dict(case=case, dose_uM=dose, **summarize(samples))
            for (case, dose), samples in series.items()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", type=int, nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--main-only", action="store_true", help="Inspect direct6 only")
    args = p.parse_args()
    groups = tuple(sorted(args.groups))
    rows = collect(ROOT / "tracks", groups, args.main_only)
    # Preview goes to stdout so incomplete batches can never replace the final table.
    preview = args.main_only or groups != GROUPS
    sink = nullcontext(sys.stdout) if preview else (ROOT / "tails.csv").open(
        "w", newline="", encoding="utf8")
    with sink as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

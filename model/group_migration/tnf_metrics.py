"""Endpoint summaries from saved TNF scenarios, independent of the solver and plots."""
import csv

import numpy as np


START_BANDS = ((0, 100), (100, 250), (250, 600))
MOVEMENT_COLUMNS = tuple(f"start_{lo}_{hi}_mean_toward_um" for lo, hi in START_BANDS)


def summarize(scenario, run):
    """Group by initial position first. Both groups use the last saved phenotype and s4."""
    x0, x1 = run["soma"][0, :, 0], run["soma"][-1, :, 0]
    phen, s4 = run["phen"][-1], run["s4"][-1]
    activated = (phen == 1) | (phen == 2)
    events = run["events"]  # time, cell index, previous state, next state
    # Count even a short excursion that started and ended between snapshots.
    ever = run["phen"][0] > 0
    ever[events[events[:, 3] > 0, 1].astype(int)] = True
    row = {"scenario": scenario, "end_time_s": float(run["t"][-1]), "n_cells": len(phen)}
    for when, x in (("start", x0), ("end", x1)):
        far = x > 250
        row[f"{when}_gt250um_end_R_or_A"] = int(activated[far].sum())
        row[f"{when}_gt250um_n"] = int(far.sum())
        row[f"{when}_gt250um_end_s4_mean"] = float(s4[far].mean()) if far.any() else np.nan

    row["start_gt250um_ever_R_or_A"] = int(ever[x0 > 250].sum())
    for i, state in enumerate("SRA"):
        row[f"end_{state}"] = int((phen == i).sum())
    row["peak_soma_TNF_nM"] = float(run["TNF_soma"].max())
    row["transitions"] = len(events)
    for src, dst in ((0, 1), (1, 2), (2, 1), (1, 0)):
        changed = (events[:, 2] == src) & (events[:, 3] == dst)
        row[f"transitions_{'SRA'[src]}_to_{'SRA'[dst]}"] = int(changed.sum())
    # Match panel H's left-closed bins. A cell at exactly 250 µm belongs to
    # the last movement bin, but does not qualify for the strict far cohort.
    for (lo, hi), key in zip(START_BANDS, MOVEMENT_COLUMNS):
        in_band = (x0 >= lo) & (x0 < hi)
        row[key] = float((x0[in_band] - x1[in_band]).mean()) if in_band.any() else np.nan
    return row


def write_summary(path, rows):
    """Write the scenario rows in input order with unrounded numeric values."""
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

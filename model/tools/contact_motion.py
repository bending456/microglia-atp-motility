"""Motion of the five other primary tips for 15 minutes after first arrival.

Use each cell's own first contact in each model. Require one identical first
family and a complete 15 min in both. The full comparison follows all five
other primary tips, including those reaching the source later. A second,
selected subset keeps only tips whose family never touches in either window.
Family contact includes live daughters. Path and growth use primary tips only.
"""
import csv
from collections import Counter

import numpy as np

import contact as model
from ramified_geometry import endpoints

CASES = ("both", "contact")
SPAN = 180  # 15 min in 5 s steps


def trajectories(stage, case, groups):
    with np.load(model.path((stage, case, 10000, 60, groups)), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["groups"], groups)
        tips, soma, d = z["tips"], z["soma"], z["length"]
        offsets = tips - soma[:, None]
        _, child = endpoints(offsets, d, z["angle"])
    hit = ((np.linalg.norm(tips, axis=-1) <= 2.) |
           ((d > 0.) & (np.linalg.norm(child + soma[:, None], axis=-1) <= 2.)))
    return tips, np.linalg.norm(offsets, axis=-1), d, hit


def main():
    rows, eligibility = [], Counter()
    for stage, groups in (("primary", model.FIRST), ("replication", model.FRESH)):
        runs = [trajectories(stage, c, groups) for c in CASES]
        for j in range(8 * len(groups)):
            first = []
            for _, _, _, hit in runs:
                times = np.flatnonzero(hit[:, j].any(1))
                if not times.size or times[0] + SPAN >= len(hit):
                    eligibility["insufficient_followup"] += 1
                    break
                t = times[0]
                family = np.flatnonzero(hit[t, j])
                if len(family) != 1:
                    eligibility["tie"] += 1
                    break
                first.append((t, family[0]))
            if len(first) != 2:
                continue
            if first[0][1] != first[1][1]:
                eligibility["different_first_family"] += 1
                continue
            eligibility["included"] += 1
            for arm in range(6):
                if arm == first[0][1]:
                    continue
                pair = []
                for case, (tips, length, d, hit), (t, a) in zip(CASES, runs, first, strict=True):
                    window = slice(t, t + SPAN + 1)
                    step = np.linalg.norm(np.diff(tips[window, j, arm], axis=0), axis=1)
                    growth = np.diff(length[window, j, arm])
                    present = d[window, j, arm] > 0.
                    assert len(step) == SPAN and np.all(np.abs(growth) <= step + 1.e-9)
                    pair.append(dict(
                        cohort=stage, group=groups[j//8], cell=j%8+1, arm=arm+1,
                        case=case, first_family=a+1, arrival_min=t/12.,
                        reaches=int(hit[window, j, arm].any()), path_um=step.sum(),
                        fraction_over_0p01um=(step > .01).mean(),
                        net_growth_um=growth.sum(), extension_um=growth.clip(min=0.).sum(),
                        withdrawal_um=(-growth).clip(min=0.).sum(),
                        daughter_births=int((~present[:-1] & present[1:]).sum())))
                for row in pair:
                    row["untouched_in_both"] = int(not any(r["reaches"] for r in pair))
                    rows.append(row)
    print("Eligibility in matched cells", dict(eligibility))
    assert sum(eligibility.values()) == 192 and len(rows) == eligibility["included"] * 10
    for restricted in (False, True):
        print("Never touch in either window" if restricted else "All five other tips")
        for case in CASES:
            s = [r for r in rows if r["case"] == case and (not restricted or r["untouched_in_both"])]
            cells = {(r["group"], r["cell"]) for r in s}
            births = sum(r["daughter_births"] for r in s)
            print(case, len(cells), "cells,", len(s), "tips,", sum(r["reaches"] for r in s), "touch,",
                  sum(r["path_um"] >= 1. for r in s), "travel at least 1 um")
            for name in ("path_um", "fraction_over_0p01um", "net_growth_um", "extension_um", "withdrawal_um"):
                print("Mean per primary tip", name, round(np.mean([r[name] for r in s]), 6))
            print("Visible daughter births", births, "per primary per hour", round(4*births/len(s), 6))
    with (model.OUT / "motion.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

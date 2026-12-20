"""Figure S12. Archived 3 h wall assay, separate from the 60 min focal runs.

python plot_wall60.py rebuilds the figure from the three wall60 CSVs.
Optional --extract refreshes the CSVs from the project archives and checks
the matched pairs against both presubmission review tables. No simulations.
"""
import argparse
from io import BytesIO
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_tissue import STYLE, INK, ORANGE, BLUE, TEAL, PURPLE


HERE = Path(__file__).resolve().parent
DATA = HERE / "source_data"
PROFILES = {"slow10": ("Uniform slowing", ORANGE), "settle": ("Pausing", BLUE),
            "spare11": ("Selective slowing", TEAL)}
GRAY = "#647585"
DT, END, EPS = 5, 10800, 1.e-6


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=0., atol=1.e-8, equal_nan=False)


def extract():
    """Reconstruct both limits from six centre-to-tip lengths in each arm."""
    review = HERE.parent / "presubmission_review/checks"
    audit = runpy.run_path(str(review / "wall.py"))
    source = HERE.parents[1] / "model/results/mechanism/wall"
    ref = pd.read_csv(source / "cells.csv")
    layouts = pd.read_csv(review / "wall.csv")
    layouts = layouts[layouts.motor.isin(PROFILES) &
                      layouts.subset.isin(["all_pairs", "omit_any_excess"])]
    distances = pd.read_csv(review / "wall_starting_distance.csv")
    cells, frames = [], []
    for motor in PROFILES:
        for group in (8, 9):
            sample = ref[(ref.motor == motor) & (ref.minutes == 180) &
                         (ref.group == group)].sort_values("cell").copy()
            check(sample.cell, np.arange(40))
            dx, total, single = audit["pairs"](motor, group)
            check(dx, sample[["intact_um", "block_um"]])
            check(np.minimum(dx[:, 0], -dx[:, 1]), sample.margin_um)
            check(sample.reversed, sample.margin_um > 0.)
            over = np.maximum(total, single) > EPS
            sample["any_excess"] = over.any(axis=(1, 2)).astype(int)
            sample["terminal_excess"] = over[:, :, -1].any(axis=1).astype(int)
            check(sample.terminal_excess, 1 - sample.clear_terminal)
            cells.append(sample)
            for arm_id, arm in enumerate(("intact", "block")):
                path = source / f"wall_{motor}_{group:02d}_{arm}.npz"
                with np.load(BytesIO(path.read_bytes()), allow_pickle=False) as f:
                    states = f["phen"]
                    check(f["soma"][0], sample[["x0_um", "y0_um"]])
                for cell, k in zip(*np.where(over[:, arm_id]), strict=True):
                    frames.append(dict(motor=motor, group=group, cell=cell, arm=arm,
                                       time_s=(k + 1)*DT, prior="SRA"[states[k, cell]],
                                       state="SRA"[states[k+1, cell]],
                                       total_excess_um=total[cell, arm_id, k],
                                       tip_excess_um=single[cell, arm_id, k]))
    pairs = pd.concat(cells, ignore_index=True)
    for r in distances.itertuples():
        band = (pairs.x0_um < 250.) if r.band250 == "within_250" else (pairs.x0_um >= 250.)
        s = pairs[(pairs.motor == r.motor) & band]
        check([len(s), s.reversed.sum(), s.intact_um.mean(), s.block_um.mean()],
              [r.pairs, r.reversals, r.intact_mean_um, r.blocked_mean_um])
    export = dict(pairs=pairs, layouts=layouts, excess=pd.DataFrame(frames))
    validate(**export)
    for key, table in export.items():
        table.to_csv(DATA / f"wall60_{key}.csv", index=False, lineterminator="\n")


def validate(pairs, layouts, excess):
    """Each excess record denotes one cell at the end of one 5 s step.

    The sparse table omits observations at or below the 1e-6 µm tolerance.
    A pair is excluded from the sensitivity subset if either arm appears.
    """
    check([len(pairs), len(layouts)], [240, 18])
    assert set(excess.arm) == {"block"}
    assert (excess.time_s.between(DT, END) & (excess.time_s % DT == 0)).all()
    assert (excess[["total_excess_um", "tip_excess_um"]].max(axis=1) > EPS).all()
    keys = ["motor", "group", "cell"]
    assert not pairs.duplicated(keys).any() and not excess.duplicated(keys + ["time_s"]).any()
    for suffix, sub in (("any", excess), ("terminal", excess[excess.time_s == END])):
        ids = set(map(tuple, sub[keys].values))
        assert ids == set(map(tuple, pairs.loc[pairs[suffix+"_excess"] == 1, keys].values))
    for r in layouts.itertuples():
        s = pairs[pairs.motor == r.motor]
        f = excess[excess.motor == r.motor].sort_values(["group", "cell", "time_s"])
        if r.layout != "pooled":
            s, f = s[s.group == int(r.layout)], f[f.group == int(r.layout)]
        if r.subset == "omit_any_excess":
            s = s[s.any_excess == 0]
        else:
            onset = f.groupby(["group", "cell"]).time_s.diff() != DT
            durations = f.groupby(onset.cumsum()).size()*DT
            assert set(f.loc[onset, "prior"] + f.loc[onset, "state"]) <= {"SR", "RA"}
            check([len(durations), durations.max(), len(f)*DT, f.total_excess_um.max(),
                   f.tip_excess_um.max(), s.terminal_excess.sum(), s.any_excess.sum()],
                  [r.either_episodes, r.either_longest_s, r.either_cell_seconds,
                   r.total_budget_peak_um, r.single_tip_peak_um, r.source_terminal_pairs,
                   r.source_affected_pairs])
        check([len(s), s.reversed.sum(), s.intact_um.mean(), s.block_um.mean()],
              [r.n_pairs, r.reversed_gt0_um, r.intact_mean_um, r.blocked_mean_um])


def time_course(ax, f, first):
    seconds = np.arange(0, END+DT, DT)
    for col, color, ls, label in (("total_excess_um", PURPLE, "-", "Total length"),
                                  ("tip_excess_um", TEAL, (0, (2, 1)), "Single tip")):
        y = f.groupby("time_s")[col].max().reindex(seconds, fill_value=0.)
        check(y[seconds <= 3600], 0.)
        ax.plot(seconds/60., y, lw=1.05, ls=ls, c=color, label=label)
    ax.set(xlim=(59, 181), xticks=[60, 90, 120, 150, 180], ylim=(-2, 68),
           yticks=[0, 20, 40, 60], xlabel="Time (min)", ylabel="Peak excess (µm)")
    if first:
        ax.legend(loc="upper left", fontsize=7.1, handlelength=1.5, handletextpad=.4,
                  borderaxespad=.15, labelspacing=.32)


def displacement(ax, s):
    ax.plot([-.53, 1.03], [0., 0.], color="#8C99A3", lw=.65, ls=(0, (2, 2)))
    for group, color, marker, label in (("8", GRAY, "s", "Layout 8"),
                                        ("pooled", INK, "D", "Pooled"),
                                        ("9", ORANGE, "o", "Layout 9")):
        y = s[s.layout == group].set_index("subset").loc[
            ["all_pairs", "omit_any_excess"], "blocked_mean_um"].to_numpy()
        ax.plot([0, 1], y, c=color, lw=1.22, marker=marker, ms=4.2,
                mec=color, mfc="white", mew=1.05)
        label_y = 2.6 if group == "9" else y.mean()+1.85
        ax.text(.5, label_y, label, ha="center", va="center", color=color, fontsize=7.)
        for j, value in enumerate(y):
            ax.text(j + (.065 if j else -.065), value,
                    f"{value:+.2f}".replace("-", "−"), ha="left" if j else "right",
                    va="center", fontsize=7., color=INK)
    ax.set(xlim=(-.56, 1.56), xticks=[0, 1], xticklabels=["All pairs", "No excess"],
           ylim=(-21, 5), yticks=[-20, -15, -10, -5, 0, 5],
           ylabel=r"Mean Δx, zero A$_{2\mathrm{A}}$ (µm)")


def margins(ax, s, color):
    ax.axhline(0., color=GRAY, lw=.6)
    ax.axvline(250., color=GRAY, lw=.6, ls=(0, (2, 2)))
    for flag, c in ((0, "#93A2AD"), (1, color)):
        data = s[s.reversed == flag]
        ax.scatter(data.x0_um, data.margin_um, s=12, c=c, edgecolors="white",
                   linewidth=.35, zorder=2)
    affected = s[s.any_excess == 1]
    ax.scatter(affected.x0_um, affected.margin_um, s=34, facecolors="none",
               edgecolors=INK, linewidth=.7, zorder=3)
    for x, subset in ((125, s[s.x0_um < 250.]), (425, s[s.x0_um >= 250.])):
        ax.text(x, 151, f"{subset.reversed.sum()}/{len(subset)}", fontsize=8.,
                ha="center", va="center")
    ax.set(xlim=(-5, 605), xticks=[0, 250, 600], ylim=(-120, 170),
           yticks=[-100, -50, 0, 50, 100, 150],
           xlabel="Starting distance (µm)", ylabel="Reversal margin (µm)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        extract()
    tables = {k: pd.read_csv(DATA/f"wall60_{k}.csv") for k in ("pairs", "layouts", "excess")}
    validate(**tables)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 3, figsize=(7.15, 6.25))
        fig.subplots_adjust(left=.08, right=.98, top=.952, bottom=.075, wspace=.44, hspace=.72)
        for j, (motor, (name, color)) in enumerate(PROFILES.items()):
            for i, ax in enumerate(axes[:, j]):
                ax.set_title(f"{chr(65+3*i+j)}   {name}")
            sub = {k: t[t.motor == motor] for k, t in tables.items()}
            time_course(axes[0, j], sub["excess"], j == 0)
            displacement(axes[1, j], sub["layouts"])
            margins(axes[2, j], sub["pairs"], color)
        out = HERE / "figures"
        out.mkdir(exist_ok=True)
        fig.savefig(out/"figure_S12.pdf")
        fig.savefig(out/"figure_S12.png", dpi=450)
        plt.close(fig)


if __name__ == "__main__":
    main()

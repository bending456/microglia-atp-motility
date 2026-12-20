"""Scenarios and figure for the TNF / receptor-regulation model (morpho.py v0.4).
Usage: python3 figs_tnf.py [--replot] [--output-dir DIR]
The default reads or saves runs_tnf/*.npz and writes the figure and CSV beside this script.
With --output-dir, all inputs and outputs are directly in DIR.

A lesion-strength ATP source (1 mM at the wall) is used, because P2X7 - and so TNF -
needs near-millimolar ATP (Hide 2000).
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from morpho import MorphParams
from run_tnf import run_all
from tnf_metrics import MOVEMENT_COLUMNS, START_BANDS, summarize, write_summary
from tnf_scenarios import A_SRC, N, SCEN, run_filename

HERE = Path(__file__).resolve().parent
PCOL = {0: "#257de0", 1: "#f2a600", 2: "#ee7fac"}
PAL = ["#257de0", "#f47230", "#00b894", "#8e44ad"]; TX2 = "#666666"
SHORT = {k: k.split(" (")[0] for k in SCEN}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replot", action="store_true", help="Read saved NPZ runs without simulating.")
    parser.add_argument("--output-dir", type=Path, help="Use this directory for the NPZ files, PNG and CSV.")
    args = parser.parse_args()
    run_dir = args.output_dir or HERE / "runs_tnf"
    output_dir = args.output_dir or HERE
    if not args.replot:
        run_all(run_dir)
    res = {}
    for nm in SCEN:
        with np.load(run_dir / run_filename(nm)) as saved:
            res[nm] = dict(saved)
    rows = [summarize(nm, r) for nm, r in res.items()]
    write_summary(output_dir / "tnf_summary.csv", rows)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 2, "xtick.color": TX2, "ytick.color": TX2, "axes.edgecolor": TX2})
    o = res["Full loop"]
    hours = o["t"][-1] / 3600
    fig = plt.figure(figsize=(15.5, 10.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)
    # A: TNF field and cells at the end
    a = fig.add_subplot(gs[0, 0])
    im = a.pcolormesh(o["x"], o["y"], o["field_T"][-1].T, cmap="OrRd", shading="auto")
    fig.colorbar(im, ax=a, shrink=0.75).set_label("TNF (nM)")
    S, Tp, P = o["soma"][-1], o["tips"][-1], o["phen"][-1]
    a.add_collection(LineCollection([[S[i], Tp[i, k]] for i in range(len(S)) for k in range(Tp.shape[1])],
                                    colors=[PCOL[int(P[i])] for i in range(len(S)) for k in range(Tp.shape[1])],
                                    linewidths=1.0, zorder=3))
    a.scatter(S[:, 0], S[:, 1], s=16, c=[PCOL[int(p)] for p in P], edgecolor="k", lw=0.4, zorder=4)
    a.axvline(0, color="#c0392b", lw=6); a.set_aspect("equal")
    a.set(xlim=(0, 600), ylim=(0, 400), xlabel="x (µm)", ylabel="y (µm)",
          title=f"A  TNF field and cells at {hours:g} h (full loop)")
    # B: how far each signal reaches
    a = fig.add_subplot(gs[0, 1])
    xs = o["x"]
    for key, col, lab in [("field_A", "#f47230", "ATP"), ("field_B", "#257de0", "ADP"),
                          ("field_N", "#8e44ad", "adenosine"), ("field_T", "#c0392b", "TNF")]:
        p = o[key][-1].mean(1)
        p = p / max(p[0], 1e-12)
        half = xs[np.argmax(p < 0.5)] if (p < 0.5).any() else np.nan
        a.semilogy(xs, p + 1e-9, color=col, label=f"{lab}  (half at {half:.0f} µm)")
    a.set(xlabel="Distance from the lesion wall (µm)", ylabel="Fraction of the value at the wall",
          ylim=(1e-6, 2), title="B  Reach of each signal at the end")
    a.legend(frameon=False, fontsize=8)
    # C: activation drive z vs distance, TNF on vs off
    a = fig.add_subplot(gs[0, 2])
    for k, nm in [(0, "Full loop"), (1, "TNF blocked")]:
        r = res[nm]
        a.scatter(r["soma"][-1][:, 0], r["z"][-1], s=20, color=PAL[k], alpha=0.85, label=SHORT[nm])
    a.set_yscale("log")
    a.set(xlabel="Soma distance from lesion (µm)", ylabel="Activation drive z (end)",
          title="C  Does activation spread beyond the ATP?")
    a.legend(frameon=False, fontsize=8)
    # D: phenotype counts, TNF on vs off
    a = fig.add_subplot(gs[1, 0])
    for k, nm in [(0, "Full loop"), (1, "TNF blocked")]:
        r = res[nm]
        ls = "-" if k == 0 else "--"
        a.plot(r["t"] / 60, (r["phen"] > 0).sum(1), color=PAL[k], ls=ls, label=f"{SHORT[nm]}: R or A")
        a.plot(r["t"] / 60, (r["phen"] == 2).sum(1), color=PAL[k], ls=":", lw=1.4,
               label=f"{SHORT[nm]}: A only")
    a.set(xlabel="Time (min)", ylabel="Cells", title="D  Activated cells", ylim=(0, N))
    a.legend(frameon=False, fontsize=7)
    # E: P2X4 surface trafficking vs distance
    a = fig.add_subplot(gs[1, 1])
    for k, nm in [(0, "Full loop"), (1, "TNF blocked")]:
        r = res[nm]
        a.scatter(r["soma"][-1][:, 0], r["s4"][-1], s=20, color=PAL[k], alpha=0.85, label=SHORT[nm])
    a.axhline(1, color=TX2, lw=0.8)
    a.set(xlabel="Soma distance from lesion (µm)", ylabel="Surface P2X4 (fold of resting)",
          title="E  Receptor density: P2X4 trafficking")
    a.legend(frameon=False, fontsize=8)
    # F: P2Y12 on the tips: expression x localization
    a = fig.add_subplot(gs[1, 2])
    r = res["Full loop"]
    loc_tip = np.array(MorphParams().loc12)[r["phen"]] / (1 - MorphParams().w_soma_atp)
    for k in range(3):
        m = np.array([(r["e12"][i] * loc_tip[i])[r["phen"][i] == k].mean() if (r["phen"][i] == k).any() else np.nan
                      for i in range(len(r["t"]))])
        a.plot(r["t"] / 60, m, color=PCOL[k], label={0: "S", 1: "R", 2: "A"}[k])
    a.set(xlabel="Time (min)", ylabel="P2Y12 density on the processes", ylim=(0, 1.6),
          title="F  Receptor localization by state (full loop)")
    a.legend(frameon=False, fontsize=8)
    # G: TNF release and local TNF over time, vs Hide 2000
    a = fig.add_subplot(gs[2, 0])
    r = res["Full loop"]
    a.plot(r["t"] / 60, r["Qtnf"].sum(1) / max(r["Qtnf"].sum(1).max(), 1e-12), color="#c0392b", label="shedding rate (norm.)")
    a.plot(r["t"] / 60, r["proTNF"].mean(1) / max(r["proTNF"].mean(1).max(), 1e-12), color="#f2a600", label="pro-TNF pool (norm.)")
    a.plot(r["t"] / 60, r["TNF_soma"].max(1) / max(r["TNF_soma"].max(1).max(), 1e-12), color="#257de0", label="peak local TNF (norm.)")
    a.axvline(60, color=TX2, ls=":", lw=1)
    a.text(62, 0.05, "Hide 2000: release detectable ~1 h", fontsize=7, color=TX2)
    a.set(xlabel="Time (min)", ylabel="Normalized", ylim=(0, 1.05), title="G  TNF production time course")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    # H: net soma movement toward the lesion, by band, all scenarios
    a = fig.add_subplot(gs[2, 1])
    w = 0.2
    for k, row in enumerate(rows):
        v = [row[key] for key in MOVEMENT_COLUMNS]
        a.bar(np.arange(3) + (k - 1.5) * w, v, w, color=PAL[k], label=SHORT[row["scenario"]])
    a.axhline(0, color=TX2, lw=0.8); a.set_xticks(range(3), [f"{lo}-{hi}" for lo, hi in START_BANDS])
    a.set(xlabel="Starting distance from lesion (µm)", ylabel="Net movement toward lesion (µm)",
          title=f"H  Soma movement in {hours:g} h")
    a.legend(frameon=False, fontsize=7)
    # I: fraction of cells activated vs distance, all scenarios
    a = fig.add_subplot(gs[2, 2])
    edges = np.arange(0, 601, 100)
    for k, (nm, r) in enumerate(res.items()):
        x1 = r["soma"][-1][:, 0]; act = r["phen"][-1] > 0
        fr = [np.mean(act[(x1 >= lo) & (x1 < lo + 100)]) if ((x1 >= lo) & (x1 < lo + 100)).any() else np.nan
              for lo in edges[:-1]]
        a.plot(edges[:-1] + 50, fr, "o-", color=PAL[k], label=SHORT[nm], ms=4)
    a.set(xlabel="Distance from lesion at the end (µm)", ylabel="Fraction in R or A state",
          title="I  Where cells end up activated")
    a.legend(frameon=False, fontsize=7)
    fig.suptitle(f"TNF feedback and receptor distribution in {N} simulated cells at {A_SRC:.0f} µM wall ATP. "
                 "Parameters are provisional.", fontsize=11)
    fig.savefig(output_dir / "tnf_overview.png", dpi=110)
    for row in rows:
        print(f"{row['scenario']:34s} end S/R/A {row['end_S']}/{row['end_R']}/{row['end_A']}"
              f" | transitions {row['transitions']} | peak soma TNF {row['peak_soma_TNF_nM']:.2f} nM"
              f" | start >250 um: end R+A {row['start_gt250um_end_R_or_A']}/{row['start_gt250um_n']},"
              f" mean end s4 {row['start_gt250um_end_s4_mean']:.2f}"
              f" | end >250 um: end R+A {row['end_gt250um_end_R_or_A']}/{row['end_gt250um_n']},"
              f" mean end s4 {row['end_gt250um_end_s4_mean']:.2f}"
              " | mean movement toward lesion by starting band (um) "
              + " ".join(f"{row[key]:+6.1f}" for key in MOVEMENT_COLUMNS))

"""Scenario runs and overview figure for the group-migration model.
Usage: python3 figs_group.py [outdir]     (~3 min on 4 cores)"""
import sys, os, dataclasses, numpy as np, matplotlib
from multiprocessing import Pool
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from group_model import simulate_group, FieldParams, AgentParams, MigParams

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
T, N, SEED = 5400.0, 40, 3
FP, MP = FieldParams(), MigParams()
SCEN = {
    "Control": dict(),
    "P2Y12 KO": dict(mp=dict(w_p2y12=0.0)),
    "ATP relay (cells release ATP)": dict(fp=dict(s_rel=0.5)),
    "Low-affinity P2Y12 (Kd 5 uM)": dict(mp=dict(koff=10.0)),
}

def run(name):
    kw = SCEN[name]
    o = simulate_group(n_cells=N, T=T, x_range=(100.0, 550.0), seed=SEED, save_every=60.0,
                       fp=dataclasses.replace(FP, **kw.get("fp", {})),
                       mp=dataclasses.replace(MP, **kw.get("mp", {})))
    np.savez_compressed(os.path.join(OUT, "runs", f"{name.split(' (')[0].replace(' ', '_')}.npz"),
                        **{k: v for k, v in o.items() if k != "src"})
    return name, o

if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    with Pool(4) as p:
        res = dict(p.map(run, list(SCEN)))
    PAL = ["#257de0", "#f47230", "#00b894", "#ee7fac"]; TX2 = "#666666"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 2, "xtick.color": TX2, "ytick.color": TX2, "axes.edgecolor": TX2})
    sx, sy, sr = FP.src_x, FP.src_y, FP.src_r
    dist = lambda P: np.hypot(P[..., 0] - sx, P[..., 1] - sy) - sr
    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)
    # A-B: control snapshots (ADP field + cells + tracks)
    o = res["Control"]
    for col, ti in enumerate([0, len(o["t"]) - 1]):
        a = fig.add_subplot(gs[0, col])
        B = o["snapB"][max(ti, 5)] if ti == 0 else o["snapB"][ti]
        im = a.pcolormesh(o["x"], o["y"], np.log10(B.T + 1e-4), cmap="Blues", vmin=-3, vmax=1.5, shading="auto")
        if ti > 0:
            P = o["pos"]
            for i in range(P.shape[1]):
                a.plot(P[:, i, 0], P[:, i, 1], color="#f47230", lw=0.8, alpha=0.6)
        a.scatter(o["pos"][ti][:, 0], o["pos"][ti][:, 1], s=28, color="#f47230", edgecolor="k", lw=0.4, zorder=3)
        a.add_patch(plt.Circle((sx, sy), sr, color="#c0392b", alpha=0.8))
        a.set_aspect("equal"); a.set_xlim(0, FP.Lx); a.set_ylim(0, FP.Ly)
        a.set(xlabel="x (µm)", ylabel="y (µm)",
              title=("A  Start (ADP field at 5 min)" if ti == 0 else f"B  Control after {o['t'][ti]/60:.0f} min, with tracks"))
    cb = fig.colorbar(im, ax=a, shrink=0.8); cb.set_label("log10 ADP (µM)")
    # C: steady ATP/ADP profiles along the midline
    a = fig.add_subplot(gs[0, 2])
    j = np.argmin(abs(o["y"] - sy))
    a.semilogy(o["x"], o["snapA"][-1][:, j] + 1e-5, color=PAL[1], label="ATP")
    a.semilogy(o["x"], o["snapB"][-1][:, j] + 1e-5, color=PAL[0], label="ADP")
    adp, ci = o["ADP"][5:].ravel(), o["CI"][5:].ravel()
    edges = np.logspace(-3, 1.5, 28); k_ = np.digitize(adp, edges)
    med = np.array([np.median(ci[k_ == i]) if (k_ == i).sum() > 5 else np.nan for i in range(1, len(edges))])
    ok = np.where(med > 0.3)[0]
    if len(ok):
        lo, hi = edges[ok.min()], edges[ok.max() + 1]
        a.axhspan(lo, hi, color="#00b894", alpha=0.15, label=f"ADP where median CI > 0.3 ({lo:.3g}-{hi:.2g} µM)")
    a.set(xlabel="Distance along path (µm)", ylabel="µM", ylim=(1e-4, 300), title="C  Nucleotide profiles, control, end")
    a.legend(frameon=False, fontsize=8)
    # D: mean distance to source vs time, all scenarios
    a = fig.add_subplot(gs[1, 0])
    for k, (nm, r) in enumerate(res.items()):
        d = dist(r["pos"])
        a.plot(r["t"] / 60, d.mean(1), color=PAL[k], label=nm)
    a.set(xlabel="Time (min)", ylabel="Mean distance to source edge (µm)", title="D  Group approach to the source")
    a.legend(frameon=False, fontsize=8)
    # E: distribution of distances at the end
    a = fig.add_subplot(gs[1, 1])
    bins = np.arange(0, 560, 25)
    d0 = dist(o["pos"][0])
    a.hist(d0, bins, histtype="step", color="k", ls="--", lw=1.2, label="Start (all)")
    for k, (nm, r) in enumerate(res.items()):
        a.hist(dist(r["pos"][-1]), bins, histtype="step", color=PAL[k], lw=1.6, label=nm)
    a.set(xlabel="Distance to source edge (µm)", ylabel="Cells", title=f"E  Where cells end up ({T/60:.0f} min)")
    a.legend(frameon=False, fontsize=7)
    # F: CI vs local ADP (all cells, all times, control and low-affinity)
    a = fig.add_subplot(gs[1, 2])
    for k, nm in [(0, "Control"), (3, "Low-affinity P2Y12 (Kd 5 uM)")]:
        r = res[nm]
        a.scatter(np.clip(r["ADP"][5:].ravel(), 1e-5, None), r["CI"][5:].ravel(), s=3, alpha=0.25, color=PAL[k], label=nm)
    a.set_xscale("log"); a.axhline(0, color=TX2, lw=0.8)
    a.set(xlabel="ADP at the cell (µM)", ylabel="Chemotactic index", title="F  Each cell's CI vs the ADP it sees")
    a.legend(frameon=False, fontsize=8, markerscale=4)
    # G-I: per-scenario readouts over time (median CI, speed, Ca)
    for col, (key, lab, sc) in enumerate([("CI", "Median CI", 1), ("speed", "Mean speed (µm/min)", 1), ("Ca", "Mean Ca²⁺ (nM)", 1e3)]):
        a = fig.add_subplot(gs[2, col])
        for k, (nm, r) in enumerate(res.items()):
            v = np.median(r[key], 1) if key == "CI" else r[key].mean(1)
            a.plot(r["t"] / 60, v * sc, color=PAL[k], label=nm)
        a.set(xlabel="Time (min)", ylabel=lab, title="GHI"[col] + "  " + lab)
    fig.suptitle("Group of 40 microglia on a 600 × 240 µm path with an ATP source (100 µM) at the left end. "
                 "Motility and field parameters are GUESS placeholders.", fontsize=11)
    fig.savefig(os.path.join(OUT, "group_overview.png"), dpi=130)
    # console summary
    for nm, r in res.items():
        d = dist(r["pos"])
        print(f"{nm:32s} mean dist {d[0].mean():5.0f} -> {d[-1].mean():5.0f} um | within 100 um: {(d[-1] < 100).sum():2d}"
              f" | min dist end {d[-1].min():4.0f} | median CI last 30 min {np.median(r['CI'][-30:]):+.2f}"
              f" | mean Ca peak {1e3*r['Ca'].mean(1).max():.0f} nM")

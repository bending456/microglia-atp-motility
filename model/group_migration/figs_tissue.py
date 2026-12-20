"""Scenarios and figure for the 2D tissue model (tissue2d.py).
Usage: python3 figs_tissue.py [--replot]   (~3 min on 4 cores; --replot reuses runs_tissue/*.npz)"""
import sys, os, dataclasses, numpy as np, matplotlib
from multiprocessing import Pool
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from tissue2d import simulate_tissue, TissueParams, MigParams

T, N, SEED, QREL = 3600.0, 80, 1, 5000.0
SCEN = {
    "No release": dict(),
    "ATP release (relay)": dict(tp=dict(Q_max=QREL)),
    "Relay + P2Y12 KO": dict(tp=dict(Q_max=QREL), mp=dict(w_p2y12=0.0)),
    "Relay, uniform medium": dict(tp=dict(Q_max=QREL, sigma_D=0.0, n_obst=0)),
}
fname = lambda nm: os.path.join(HERE, "runs_tissue", nm.replace(" ", "_").replace(",", "").replace("(", "").replace(")", "") + ".npz")

def run(nm):
    kw = SCEN[nm]
    o = simulate_tissue(n_cells=N, T=T, seed=SEED, save_every=20.0,
                        tp=dataclasses.replace(TissueParams(), **kw.get("tp", {})),
                        mp=dataclasses.replace(MigParams(), **kw.get("mp", {})))
    o["snapA"], o["snapB"] = o["snapA"][::3], o["snapB"][::3]        # fields once a minute
    np.savez_compressed(fname(nm), **o)
    return nm, o

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "runs_tissue"), exist_ok=True)
    if "--replot" in sys.argv:
        res = {nm: dict(np.load(fname(nm))) for nm in SCEN}
    else:
        with Pool(4) as p:
            res = dict(p.map(run, list(SCEN)))
    PAL = ["#257de0", "#f47230", "#00b894", "#ee7fac"]; TX2 = "#666666"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 2, "xtick.color": TX2, "ytick.color": TX2, "axes.edgecolor": TX2})
    fig = plt.figure(figsize=(15, 10.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)
    o = res["ATP release (relay)"]
    # A: medium (D map + obstacles)
    a = fig.add_subplot(gs[0, 0])
    im = a.pcolormesh(o["x"], o["y"], o["D"].T, cmap="Greys_r", shading="auto", vmin=0, vmax=400)
    fig.colorbar(im, ax=a, shrink=0.8).set_label("Local D (µm²/s)")
    a.scatter(o["pos"][0][:, 0], o["pos"][0][:, 1], s=14, color="#f47230", edgecolor="k", lw=0.3)
    a.axvline(0, color="#c0392b", lw=6)
    a.set_aspect("equal"); a.set(xlim=(0, 600), ylim=(0, 400), xlabel="x (µm)", ylabel="y (µm)",
                                 title="A  Crowded medium and starting cells (red wall = ATP source)")
    # B-C: relay ADP field at a wave and at the end, with tracks
    for col, ti_min in [(1, None), (2, -1)]:
        a = fig.add_subplot(gs[0, col])
        if ti_min is None:   # once-a-minute frame (after 5 min) with the most cells releasing
            nrel = (o["Q"] > 0.05 * QREL).sum(1)[::3]; nrel[:5] = -1
            fi = int(np.argmax(nrel)); ti = 3 * fi
        else:
            ti, fi = len(o["t"]) - 1, len(o["snapB"]) - 1
        im = a.pcolormesh(o["x"], o["y"], np.log10(o["snapB"][fi].T + 1e-4), cmap="Blues", vmin=-3, vmax=1.2, shading="auto")
        if ti_min is not None:
            P = o["pos"]
            for i in range(P.shape[1]):
                a.plot(P[:, i, 0], P[:, i, 1], color="#f47230", lw=0.6, alpha=0.6)
        rel = o["Q"][ti] > 0.05 * QREL
        a.scatter(o["pos"][ti][~rel, 0], o["pos"][ti][~rel, 1], s=14, color="#f47230", edgecolor="k", lw=0.3)
        a.scatter(o["pos"][ti][rel, 0], o["pos"][ti][rel, 1], s=30, color="#ffd400", edgecolor="k", lw=0.5, label="releasing ATP")
        a.set_aspect("equal"); a.set(xlim=(0, 600), ylim=(0, 400), xlabel="x (µm)",
                                     title=(f"B  Relay: ADP field at {o['t'][ti]/60:.1f} min" if ti_min is None else
                                            f"C  Relay: after {o['t'][ti]/60:.0f} min, with tracks"))
        if ti_min is None: a.legend(frameon=False, fontsize=8, loc="upper right")
    fig.colorbar(im, ax=a, shrink=0.8).set_label("log10 ADP (µM)")
    # D: kymograph of Ca (cells sorted by starting x) for relay vs no release
    for col, nm in [(0, "No release"), (1, "ATP release (relay)")]:
        a = fig.add_subplot(gs[1, col])
        r = res[nm]; order = np.argsort(r["pos"][0][:, 0])
        im = a.pcolormesh(r["t"] / 60, r["pos"][0][order, 0], r["Ca"][:, order].T * 1e3, cmap="magma", vmin=80, vmax=350, shading="auto")
        a.set(xlabel="Time (min)", ylabel="Cell's starting x (µm)", title=f"{'DE'[col]}  Ca²⁺ in each cell: {nm}")
    fig.colorbar(im, ax=a, shrink=0.8).set_label("Ca²⁺ (nM)")
    # F: number of cells releasing vs time
    a = fig.add_subplot(gs[1, 2])
    for k, (nm, r) in enumerate(res.items()):
        if nm == "No release": continue
        a.plot(r["t"] / 60, (r["Q"] > 0.05 * QREL).sum(1), color=PAL[k], lw=1.2, label=nm)
    a.set(xlabel="Time (min)", ylabel="Cells releasing ATP", title="F  Release events (relay runs)"); a.legend(frameon=False, fontsize=8)
    # G: cells within 150 um of the source wall
    a = fig.add_subplot(gs[2, 0])
    for k, (nm, r) in enumerate(res.items()):
        a.plot(r["t"] / 60, (r["pos"][:, :, 0] < 150).sum(1), color=PAL[k], label=nm)
    a.set(xlabel="Time (min)", ylabel="Cells within 150 µm of source", title="G  Recruitment to the source"); a.legend(frameon=False, fontsize=8)
    # H: mean x displacement by starting zone
    a = fig.add_subplot(gs[2, 1])
    zones = [(0, 150), (150, 300), (300, 450), (450, 600)]
    w = 0.2
    for k, (nm, r) in enumerate(res.items()):
        x0, x1 = r["pos"][0][:, 0], r["pos"][-1][:, 0]
        v = [np.mean(x0[(x0 >= lo) & (x0 < hi)] - x1[(x0 >= lo) & (x0 < hi)]) for lo, hi in zones]
        a.bar(np.arange(4) + (k - 1.5) * w, v, w, color=PAL[k], label=nm)
    a.set_xticks(range(4), [f"{lo}-{hi}" for lo, hi in zones]); a.axhline(0, color=TX2, lw=0.8)
    a.set(xlabel="Starting x (µm)", ylabel="Net move toward source (µm)", title=f"H  Net movement toward source in {T/60:.0f} min")
    a.legend(frameon=False, fontsize=7)
    # I: median CI
    a = fig.add_subplot(gs[2, 2])
    for k, (nm, r) in enumerate(res.items()):
        a.plot(r["t"] / 60, np.convolve(np.median(r["CI"], 1), np.ones(9) / 9, "same"), color=PAL[k], label=nm)
    a.set(xlabel="Time (min)", ylabel="Median chemotactic index (3 min avg)", title="I  Directed motion")
    fig.suptitle("80 point microglia in a crowded 600 × 400 µm tissue; ATP wall source (30 µM) at x = 0, other walls absorb ATP. "
                 "All parameters are GUESS placeholders.", fontsize=11)
    fig.savefig(os.path.join(HERE, "tissue_overview.png"), dpi=125)
    for nm, r in res.items():
        x0, x1 = r["pos"][0][:, 0], r["pos"][-1][:, 0]
        print(f"{nm:24s} near-source {int((x0<150).sum())}->{int((x1<150).sum())} | mean x {x0.mean():.0f}->{x1.mean():.0f}"
              f" | release events peak {(r['Q'] > 0.05*QREL).sum(1).max()} | median CI {np.median(r['CI']):+.2f}"
              f" | max Ca {1e3*r['Ca'].max():.0f} nM")

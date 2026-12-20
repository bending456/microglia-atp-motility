"""Side-by-side GIF: ramified start (ADP field) and pre-activated cells (adenosine field).
Usage: python3 animate_morpho.py /abs/out.gif"""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.animation import FuncAnimation, PillowWriter
HERE = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1]
runs = [("Ramified_start.npz", "field_B", "Blues", (-3, 1.2), "Ramified start  (background: ADP)"),
        ("Pre-activated.npz", "field_N", "Purples", (-3, 0.5), "Pre-activated, LPS-like  (background: adenosine)")]
PCOL = np.array(["#257de0", "#f2a600", "#ee7fac"])
D = [dict(np.load(os.path.join(HERE, "runs_morpho", f))) for f, *_ in runs]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), dpi=60, constrained_layout=True)
arts = []
for a, d, (_, key, cmap, (lo, hi), title) in zip(axs, D, runs):
    im = a.pcolormesh(d["x"], d["y"], np.log10(d[key][0].T + 1e-4), cmap=cmap, vmin=lo, vmax=hi, shading="auto")
    a.contour(d["x"], d["y"], d["D"].T, levels=[20], colors="#999999", linewidths=0.5)
    a.axvline(0, color="#c0392b", lw=6)
    lc = LineCollection([], linewidths=1.2); a.add_collection(lc)
    sc = a.scatter(d["soma"][0][:, 0], d["soma"][0][:, 1], s=22, edgecolor="k", lw=0.4, zorder=4)
    a.set_aspect("equal"); a.set(xlim=(0, 600), ylim=(0, 400), xticks=[], yticks=[]); a.set_title(title, fontsize=10)
    arts.append((im, lc, sc, key))
ttl = fig.suptitle("")
for k, lab in enumerate(["S surveillant", "R reactive", "A amoeboid"]):
    axs[0].scatter([], [], color=PCOL[k], label=lab)
axs[0].legend(loc="upper right", fontsize=8, framealpha=0.8)
frames = range(0, len(D[0]["t"]), 2)

def upd(i):
    for d, (im, lc, sc, key) in zip(D, arts):
        fi = int(np.argmin(abs(d["field_t"] - d["t"][i])))
        im.set_array(np.log10(d[key][fi].T + 1e-4).ravel())
        S, Tp, P = d["soma"][i], d["tips"][i], d["phen"][i]
        lc.set_segments([[S[c], Tp[c, k]] for c in range(len(S)) for k in range(Tp.shape[1])])
        lc.set_color(np.repeat(PCOL[P], Tp.shape[1]))
        sc.set_offsets(S); sc.set_color(PCOL[P]); sc.set_edgecolor("k")
    ttl.set_text(f"t = {D[0]['t'][i]/60:5.0f} min")

FuncAnimation(fig, upd, frames=frames).save(out, writer=PillowWriter(fps=8))

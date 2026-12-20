"""GIF of a tissue run. Usage: python3 animate_tissue.py runs_tissue/ATP_release_relay.npz /abs/out.gif"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
d = np.load(sys.argv[1]); out = sys.argv[2]
x, y, t, P, B, Ca, D = d["x"], d["y"], d["t"], d["pos"], d["snapB"], d["Ca"], d["D"]
fig, a = plt.subplots(figsize=(8, 5), dpi=60, constrained_layout=True)
a.contour(x, y, D.T, levels=[20], colors="#999999", linewidths=0.6)          # obstacles
im = a.pcolormesh(x, y, np.log10(B[0].T + 1e-4), cmap="Blues", vmin=-3, vmax=1.2, shading="auto", zorder=0)
fig.colorbar(im, ax=a, shrink=0.8).set_label("log10 ADP (µM), updated each minute")
a.axvline(0, color="#c0392b", lw=6)
sc = a.scatter(P[0][:, 0], P[0][:, 1], s=26, c=Ca[0] * 1e3, cmap="magma", vmin=80, vmax=350, edgecolor="k", lw=0.4, zorder=3)
a.set_aspect("equal"); a.set(xlim=(0, 600), ylim=(0, 400), xlabel="x (µm)", ylabel="y (µm)")
ttl = a.set_title("")
def upd(i):
    im.set_array(np.log10(B[min(i // 3, len(B) - 1)].T + 1e-4).ravel())
    sc.set_offsets(P[i]); sc.set_array(Ca[i] * 1e3)
    ttl.set_text(f"t = {t[i]/60:4.1f} min   (cell colour = Ca²⁺, 80-350 nM)")
FuncAnimation(fig, upd, frames=range(0, len(t), 2)).save(out, writer=PillowWriter(fps=8))

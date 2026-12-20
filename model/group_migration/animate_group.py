"""GIF of one saved run. Usage: python3 animate_group.py runs/Control.npz out.gif"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
d = np.load(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else "group_migration.gif"
x, y, t, P, B, CI = d["x"], d["y"], d["t"], d["snap_pos"], d["snapB"], d["CI"]
fig, a = plt.subplots(figsize=(8, 3.8), dpi=80, constrained_layout=True)
im = a.pcolormesh(x, y, np.log10(B[0].T + 1e-4), cmap="Blues", vmin=-3, vmax=1.5, shading="auto")
fig.colorbar(im, ax=a, shrink=0.8).set_label("log10 ADP (µM)")
a.add_patch(plt.Circle((0, 120), 20, color="#c0392b", alpha=0.8))
sc = a.scatter(P[0][:, 0], P[0][:, 1], s=40, c=CI[0], cmap="RdYlGn", vmin=-1, vmax=1, edgecolor="k", lw=0.4)
a.set_aspect("equal"); a.set_xlim(x[0], x[-1]); a.set_ylim(y[0], y[-1]); a.set(xlabel="x (µm)", ylabel="y (µm)")
ttl = a.set_title("")
frames = range(0, len(t), 2)
def upd(i):
    im.set_array(np.log10(B[i].T + 1e-4).ravel()); sc.set_offsets(P[i]); sc.set_array(CI[i])
    ttl.set_text(f"t = {t[i]/60:.0f} min   (cell colour = chemotactic index)")
    return im, sc, ttl
FuncAnimation(fig, upd, frames=frames).save(out, writer=PillowWriter(fps=8))

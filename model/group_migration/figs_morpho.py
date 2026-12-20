"""Scenarios and figure for the process + phenotype model (morpho.py).
Usage: python3 figs_morpho.py [--replot]     (~8 min on 4 cores; --replot reuses runs_morpho/*.npz)"""
import sys, os, dataclasses, numpy as np, matplotlib
from multiprocessing import Pool
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from morpho import simulate_morpho, MorphParams, MorphoTissueParams, PHEN

T, N, SEED = float(os.environ.get("MORPHO_T", 3 * 3600.0)), 40, 2
MO = MorphParams()
SCEN = {
    "Ramified start (full model)": dict(),
    "Dot cells (no arms, no states)": dict(fixed_processes=True, ell0=(7.5, 7.5, 7.5), init_phen=2,
                                           allow_transitions=False, e12=(1, 1, 1), eA=(0, 0, 0), e4=(1, 1, 1)),
    "Pre-activated (LPS-like)": dict(init_phen=2),
    "Pre-activated + A2A block": dict(init_phen=2, eA=(0, 0, 0)),
}
SHORT = {k: k.split(" (")[0] if "(" in k else k for k in SCEN}
fname = lambda nm: os.path.join(HERE, "runs_morpho", nm.split(" (")[0].replace(" ", "_").replace("+", "plus") + ".npz")
PCOL = {0: "#257de0", 1: "#f2a600", 2: "#ee7fac"}          # S, R, A
PAL = ["#257de0", "#f47230", "#00b894", "#8e44ad"]; TX2 = "#666666"

def run(nm):
    mo = dataclasses.replace(MO, **SCEN[nm])
    o = simulate_morpho(n_cells=N, T=T, mo=mo, seed=SEED, save_every=60.0, field_every=120.0)
    np.savez_compressed(fname(nm), **o)
    return nm, o

def draw_cells(a, soma, tips, phen, lw=1.0, s=16):
    segs = [[soma[i], tips[i, k]] for i in range(len(soma)) for k in range(tips.shape[1])]
    cols = [PCOL[int(phen[i])] for i in range(len(soma)) for k in range(tips.shape[1])]
    a.add_collection(LineCollection(segs, colors=cols, linewidths=lw, zorder=3))
    a.scatter(soma[:, 0], soma[:, 1], s=s, c=[PCOL[int(p)] for p in phen], edgecolor="k", lw=0.4, zorder=4)

def setup(a, title):
    a.set_aspect("equal"); a.set(xlim=(0, 600), ylim=(0, 400), xlabel="x (µm)", title=title)
    a.axvline(0, color="#c0392b", lw=6)

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "runs_morpho"), exist_ok=True)
    if "--replot" in sys.argv:
        res = {nm: dict(np.load(fname(nm))) for nm in SCEN}
    else:
        with Pool(4) as p:
            res = dict(p.map(run, list(SCEN)))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "lines.linewidth": 2, "xtick.color": TX2, "ytick.color": TX2, "axes.edgecolor": TX2})
    fig = plt.figure(figsize=(15.5, 14), constrained_layout=True)
    gs = fig.add_gridspec(4, 3)
    o = res["Ramified start (full model)"]
    t = o["t"]; ft = o["field_t"]
    # A-C: snapshots of the ramified run
    for col, (tmin, lab) in enumerate([(0, "A  Start: ramified cells in the crowded medium"),
                                       (30, "B  30 min: processes turn toward the source"),
                                       (T / 60, "C  End: phenotype and soma tracks")]):
        a = fig.add_subplot(gs[0, col])
        ti = int(np.argmin(abs(t - tmin * 60))); fi = int(np.argmin(abs(ft - tmin * 60)))
        if col == 0:
            a.pcolormesh(o["x"], o["y"], o["D"].T, cmap="Greys_r", shading="auto", vmin=0, vmax=400)
        else:
            im = a.pcolormesh(o["x"], o["y"], np.log10(o["field_B"][fi].T + 1e-4), cmap="Blues", vmin=-3, vmax=1.2, shading="auto")
        if col == 2:
            S = o["soma"]
            for i in range(S.shape[1]):
                a.plot(S[:, i, 0], S[:, i, 1], color="#333333", lw=0.8)
        draw_cells(a, o["soma"][ti], o["tips"][ti], o["phen"][ti])
        setup(a, lab)
    fig.colorbar(im, ax=a, shrink=0.75).set_label("log10 ADP (µM)")
    for k, nm in enumerate(PHEN):
        a.scatter([], [], color=PCOL[k], label={"S": "S surveillant (ramified)", "R": "R reactive", "A": "A amoeboid"}[nm])
    a.legend(frameon=False, fontsize=7, loc="upper right")
    # D: phenotype counts and transitions
    a = fig.add_subplot(gs[1, 0])
    cnt = np.array([np.bincount(p, minlength=3) for p in o["phen"]])
    a.stackplot(t / 60, cnt.T, colors=[PCOL[0], PCOL[1], PCOL[2]], labels=["S", "R", "A"], alpha=0.85)
    ev = o["events"]
    txt = ", ".join(f"{PHEN[i]}→{PHEN[j]} {int(((ev[:, 2] == i) & (ev[:, 3] == j)).sum())}"
                    for i in range(3) for j in range(3) if i != j and ((ev[:, 2] == i) & (ev[:, 3] == j)).any())
    a.set(xlabel="Time (min)", ylabel="Cells", ylim=(0, N), title="D  Phenotype states, ramified run")
    a.text(0.02, 0.04, "Transitions: " + (txt or "none"), transform=a.transAxes, fontsize=8, color="k",
           bbox=dict(facecolor="white", alpha=0.8, lw=0))
    a.legend(frameon=False, fontsize=8, loc="upper right")
    # E: process orientation toward the source by starting band
    a = fig.add_subplot(gs[1, 1])
    x0 = o["soma"][0][:, 0]
    bands = [(0, 100), (100, 250), (250, 600)]
    for k, (lo, hi) in enumerate(bands):
        sel = (x0 >= lo) & (x0 < hi)
        v = o["tips"][:, sel] - o["soma"][:, sel][:, :, None, :]
        L = np.hypot(v[..., 0], v[..., 1]); cx = -v[..., 0] / np.maximum(L, 1e-9)
        a.plot(t / 60, ((L * cx).sum(2) / L.sum(2)).mean(1), color=PAL[k], label=f"starting {lo}-{hi} µm")
    a.axhline(0, color=TX2, lw=0.8)
    a.set(xlabel="Time (min)", ylabel="Length-weighted cos(angle to source)", title="E  Process convergence (ramified run)")
    a.legend(frameon=False, fontsize=8)
    # F: sensing reach: mean tip PIP3 (10-40 min) vs soma distance, arms vs dot
    a = fig.add_subplot(gs[1, 2])
    for k, nm in [(0, "Ramified start (full model)"), (1, "Dot cells (no arms, no states)")]:
        r = res[nm]; w = (r["t"] >= 600) & (r["t"] <= 2400)
        a.scatter(r["soma"][w][:, :, 0].mean(0), r["Ptip"][w].mean(0), s=18, color=PAL[k], label=SHORT[nm], alpha=0.8)
    a.set_yscale("log"); a.set_ylim(1e-4, 0.5)
    a.set(xlabel="Soma distance from source wall (µm)", ylabel="Mean process-tip PIP3, 10-40 min",
          title="F  How far away cells detect the source")
    a.legend(frameon=False, fontsize=8)
    # G: net soma movement toward source by band, all runs
    a = fig.add_subplot(gs[2, 0])
    wbar = 0.2
    for k, (nm, r) in enumerate(res.items()):
        x0r, x1r = r["soma"][0][:, 0], r["soma"][-1][:, 0]
        v = [np.mean(x0r[(x0r >= lo) & (x0r < hi)] - x1r[(x0r >= lo) & (x0r < hi)]) for lo, hi in bands]
        a.bar(np.arange(3) + (k - 1.5) * wbar, v, wbar, color=PAL[k], label=SHORT[nm])
    a.set_xticks(range(3), [f"{lo}-{hi}" for lo, hi in bands]); a.axhline(0, color=TX2, lw=0.8)
    a.set(xlabel="Starting distance from source (µm)", ylabel="Net soma movement toward source (µm)",
          title=f"G  Soma movement in {T/3600:.0f} h")
    a.legend(frameon=False, fontsize=7)
    # H: CI toward source (cells 50-250 um from the wall), all runs
    a = fig.add_subplot(gs[2, 1])
    for k, (nm, r) in enumerate(res.items()):
        xs = r["soma"][:, :, 0]; ci = -r["CIvec"][:, :, 0]
        m = np.array([ci[i][(xs[i] > 50) & (xs[i] < 250)].mean() if ((xs[i] > 50) & (xs[i] < 250)).any() else np.nan
                      for i in range(len(xs))])
        a.plot(r["t"] / 60, np.convolve(np.nan_to_num(m), np.ones(5) / 5, "same"), color=PAL[k], label=SHORT[nm])
    a.axhline(0, color=TX2, lw=0.8)
    a.set(xlabel="Time (min)", ylabel="Mean CI toward source (cells 50-250 µm)", title="H  Attraction vs repulsion")
    a.legend(frameon=False, fontsize=7)
    # I: pre-activated snapshot with adenosine field
    a = fig.add_subplot(gs[2, 2])
    r = res["Pre-activated (LPS-like)"]
    im = a.pcolormesh(r["x"], r["y"], np.log10(r["field_N"][-1].T + 1e-4), cmap="Purples", vmin=-3, vmax=0.5, shading="auto")
    S = r["soma"]
    for i in range(S.shape[1]):
        a.plot(S[:, i, 0], S[:, i, 1], color="#333333", lw=0.8)
    draw_cells(a, S[-1], r["tips"][-1], r["phen"][-1])
    setup(a, "I  Pre-activated cells after 3 h (adenosine field)")
    fig.colorbar(im, ax=a, shrink=0.75).set_label("log10 adenosine (µM)")
    # J: soma speed by phenotype (ramified run)
    a = fig.add_subplot(gs[3, 0])
    sp = np.hypot(o["vsoma"][..., 0], o["vsoma"][..., 1])
    for k in range(3):
        m = np.array([sp[i][o["phen"][i] == k].mean() if (o["phen"][i] == k).any() else np.nan for i in range(len(t))])
        a.plot(t / 60, m, color=PCOL[k], label=PHEN[k], lw=1.5)
    a.set(xlabel="Time (min)", ylabel="Soma speed (µm/min)", title="J  Soma speed by phenotype (ramified run)")
    a.legend(frameon=False, fontsize=8)
    # K: activation integrator z vs distance at end (ramified run), coloured by phenotype
    a = fig.add_subplot(gs[3, 1])
    a.scatter(o["soma"][-1][:, 0], o["z"][-1], c=[PCOL[int(p)] for p in o["phen"][-1]], s=22, edgecolor="k", lw=0.3)
    a.set(xlabel="Soma distance from source wall (µm)", ylabel="Activation drive z (end)",
          title="K  What drives the state transitions")
    # L: fraction of soma movement away from the source, by run
    a = fig.add_subplot(gs[3, 2])
    names, fr_away, fr_tow = [], [], []
    for k, (nm, r) in enumerate(res.items()):
        dx = np.diff(r["soma"][:, :, 0], axis=0); mv = np.abs(dx) > 0.05
        names.append(SHORT[nm].replace(" + ", "\n+ ")); fr_away.append((dx[mv] > 0).mean()); fr_tow.append((dx[mv] < 0).mean())
    a.bar(range(4), fr_tow, color="#00b894", label="toward source")
    a.bar(range(4), fr_away, bottom=fr_tow, color="#e74c3c", label="away from source")
    a.set_xticks(range(4), names, fontsize=7); a.set(ylabel="Share of 1-min soma moves", ylim=(0, 1),
                                                     title="L  Which way somata move")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Microglia with processes and phenotype states: 40 cells, 600 × 400 µm crowded tissue, ATP wall at x = 0 (30 µM). "
                 "All parameters are GUESS placeholders.", fontsize=11)
    fig.savefig(os.path.join(HERE, "morpho_overview.png"), dpi=110)
    for nm, r in res.items():
        x0r, x1r = r["soma"][0][:, 0], r["soma"][-1][:, 0]
        ev = r["events"]
        cnt = np.bincount(r["phen"][-1], minlength=3)
        dx = np.diff(r["soma"][:, :, 0], axis=0); mv = np.abs(dx) > 0.05
        print(f"{nm:32s} dx toward src by band " +
              " ".join(f"{np.mean(x0r[(x0r>=lo)&(x0r<hi)]-x1r[(x0r>=lo)&(x0r<hi)]):+6.1f}" for lo, hi in bands) +
              f" | end S/R/A {cnt} | transitions {len(ev)} | moves away {(dx[mv]>0).mean():.2f}")

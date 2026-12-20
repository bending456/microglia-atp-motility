import sys, json, dataclasses, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from p2x_markov import load_calibrated
from ca_cascade import MicrogliaCa, CaParams
m4, m7 = load_calibrated(sys.argv[1])
with open(sys.argv[2], encoding="utf-8") as stream:
    cp = CaParams(**json.load(stream)["params"])
out = sys.argv[3]
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; TX, TX2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": .6, "lines.linewidth": 2, "xtick.color": TX2, "ytick.color": TX2, "axes.edgecolor": TX2})
prot = lambda A: [(5, 0.0), (30, A), (85, 0.0)]
def run(A, **kw):
    pre = 300.0 if kw.get("serca_block") else (30.0 if kw.get("ext_ca", 1) == 0 else 0.0)
    cell = MicrogliaCa(m4, m7, cp=dataclasses.replace(cp, **kw))
    return cell.simulate(prot(A), max_step=0.1, pre_equilibrate=pre)
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
def bar(a, y):
    a.axvspan(5, 35, color="#f2f2f2", zorder=0); a.text(29, y, "ATP", color=TX2, fontsize=8)
# A doses
for k, A in enumerate([1e-6, 10e-6, 100e-6, 1e-3]):
    t, Y, f = run(A)
    lab = f"{A*1e6:g} µM" if A < 1e-3 else "1 mM"
    ax[0,0].plot(t, f["Ca"]*1e3, color=PAL[k], label=lab)
    print(lab, "peak nM", round(f["Ca"].max()*1e3), "Ca at 120 s nM", round(np.interp(120, t, f["Ca"])*1e3))
ax[0,0].set_xlim(0, 80); ax[0,0].legend(frameon=False, fontsize=8, title="ATP", title_fontsize=8); bar(ax[0,0], ax[0,0].get_ylim()[1]*0.95)
ax[0,0].set(xlabel="Time (s)", ylabel="Cytosolic [Ca²⁺] (nM)", title="A  [Ca²⁺]i response to a 30 s ATP application")
# B flux decomposition at 100 uM and 1 mM
for A, ls in [(100e-6, "-"), (1e-3, ":")]:
    t, Y, f = run(A)
    for k, (key, lab) in enumerate([("P2X4", "P2X4 entry"), ("P2X7", "P2X7 entry"), ("ER_release", "ER net release"), ("SOCE", "SOCE (above rest)")]):
        y = f[key] - (f[key][0] if key == "SOCE" else 0)
        ax[0,1].plot(t, y, color=PAL[k], ls=ls, label=lab if A == 100e-6 else None)
ax[0,1].set_xlim(0, 60); ax[0,1].legend(frameon=False, fontsize=8, loc="upper right")
bar(ax[0,1], ax[0,1].get_ylim()[1]*0.95)
ax[0,1].set(xlabel="Time (s)", ylabel="Free Ca²⁺ flux into cytosol (µM/s)", title="B  Where the Ca²⁺ comes from\n(solid 100 µM ATP, dotted 1 mM)")
# C/D in silico pharmacology
conds = [("Control", {}), ("P2Y blocked", {"w_p2y": 0.0}), ("P2X4 blocked", {"w_p2x4": 0.0}),
         ("Ca-free bath", {"ext_ca": 0.0}), ("Thapsigargin (5 min preincubation)", {"serca_block": 1.0})]
for a, A, extra in [(ax[1,0], 100e-6, None), (ax[1,1], 1e-3, ("P2X7 blocked", {"w_p2x7": 0.0}))]:
    cc = conds + ([extra] if extra else [])
    for k, (lab, kw) in enumerate(cc):
        t, Y, f = run(A, **kw); col = PAL[k] if k < 5 else "#6a4ce2"
        a.plot(t, f["Ca"]*1e3, color=col, label=lab, lw=2 if k else 2.6)
        print(A, lab, "peak", round(f["Ca"].max()*1e3))
    a.set_xlim(0, 80); a.legend(frameon=False, fontsize=8); bar(a, a.get_ylim()[1]*0.95)
    a.set(xlabel="Time (s)", ylabel="Cytosolic [Ca²⁺] (nM)",
          title=f"{'C' if A < 1e-3 else 'D'}  In-silico pharmacology, {'100 µM' if A < 1e-3 else '1 mM'} ATP")
fig.supxlabel("Simulated. Ca²⁺-module targets are placeholders until fitted to microglial imaging data.", fontsize=8, color=TX2)
fig.savefig(out, dpi=150)

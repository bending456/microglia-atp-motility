"""Overview figure for the migration model. Usage: python3 figs_mig.py out.png [--competitive]"""
import argparse, sys, os, dataclasses, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from migration_model import load_default, MigParams, calibrated_params

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", nargs="?", default="migration_overview.png")
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--competitive", action="store_true")
mode.add_argument("--calibrated", action="store_true")
parser.add_argument("--legacy-bath", action="store_true", help="Replay v0.4.1 panel D bath gradient")
args = parser.parse_args()
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]; TX, TX2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": .6, "lines.linewidth": 2, "xtick.color": TX2, "ytick.color": TX2,
    "axes.edgecolor": TX2})
MP = calibrated_params() if args.calibrated else MigParams(sensing="competitive" if args.competitive else "local")

def cell(mp_kw=None, **ca_kw):
    return load_default(dataclasses.replace(MP, **(mp_kw or {})), **ca_kw)

def run(c, T=1800, ATP=0.0, ADP=0.0, g=0.0, cafree=False):
    pre = 120.0 if cafree else 0.0
    return c.simulate_mig([dict(dur=30, ATP=0, ADP=0), dict(dur=T, ATP=ATP, ADP=ADP, grad=g)],
                          pre_equilibrate=pre)

at = lambda t, r, k, tt: float(np.interp(tt, t, r[k]))
fig, ax = plt.subplots(2, 3, figsize=(15, 8.2), constrained_layout=True)

# A: uniform ADP 2.5 uM (Jairaman 2022 open-field protocol): Ca, Akt, speed
c0 = cell()
t, Y, r = run(c0, ADP=2.5, T=1200)
tm = (t - 30) / 60
a = ax[0, 0]
a.plot(tm, r["Ca"] * 1e3 / (r["Ca"].max() * 1e3), color=PAL[0], label="Ca²⁺ (norm. to peak)")
a.plot(tm, r["Akt"] / r["Akt"].max(), color=PAL[1], label="pAkt (norm.)")
a.plot(tm, r["speed"] / r["speed"].max(), color=PAL[2], label="speed (norm.)")
a.axvspan(0, tm[-1], color="#f4f4f4", zorder=0)
a.set(xlabel="Time after ADP (min)", ylabel="Normalized", title="A  Ca²⁺, pAkt and speed at 2.5 µM ADP")
a.legend(frameon=False, fontsize=8, loc="center right")
print(f"A: Ca peak {r['Ca'].max()*1e3:.0f} nM, speed rest {r['speed'][0]:.2f} -> 15 min {at(t, r, 'speed', 930):.2f} um/min")

# B: chemokinesis pharmacology (speed at 15 min, 2.5 uM ADP)
conds = [("No ADP", cell(), dict(ADP=0.0)), ("ADP", cell(), dict(ADP=2.5)),
         ("ADP + P2Y12 block", cell({"w_p2y12": 0.0}), dict(ADP=2.5)),
         ("ADP + PI3K block", cell({"pi3k_block": 1.0}), dict(ADP=2.5)),
         ("ADP, Ca²⁺-free", cell(ext_ca=0.0), dict(ADP=2.5, cafree=True))]
vals = []
for lab, c, kw in conds:
    t, Y, r = run(c, T=900, **kw); vals.append(r["speed"][-1])
a = ax[0, 1]
y = np.arange(len(conds))[::-1]
a.barh(y, vals, color=PAL[0], height=0.55)
for yi, v in zip(y, vals):
    a.text(v + 0.05, yi, f"{v:.1f}", va="center", color=TX, fontsize=9)
a.set_yticks(y, [c[0] for c in conds]); a.grid(axis="y", visible=False)
a.set(xlabel="Speed at 15 min (µm/min)", title="B  Chemokinesis, in-silico pharmacology")
print("B:", dict(zip([c[0] for c in conds], np.round(vals, 2))))

# C: sensing window: CI vs concentration in a shallow gradient (g = 0.04)
a = ax[0, 2]
concs = np.logspace(-2.5, 3, 17)
for k, key in enumerate(["ADP", "ATP"]):
    ci2, ci10 = [], []
    for C in concs:
        t, Y, r = run(c0, T=600, g=0.04, **{key: C})
        ci2.append(at(t, r, "CI", 150)); ci10.append(r["CI"][-1])
    a.plot(concs, ci2, color=PAL[k], label=f"{key}, 2 min")
    a.plot(concs, ci10, color=PAL[k], ls=":", label=f"{key}, 10 min")
    print(f"C {key}: peak CI(2min) {max(ci2):.2f} at {concs[int(np.argmax(ci2))]:.3g} uM")
a.axhline(0, color=TX2, lw=.8)
a.set(xscale="log", xlabel="Mean concentration (µM)", ylabel="Chemotactic index",
      title="C  4% gradient without hydrolysis")
a.set_ylim(top=a.get_ylim()[1] * 1.24)
a.legend(frameon=False, fontsize=8, loc="upper center", ncols=2)

# D: process extension toward a point source (effective source concentrations)
a = ax[1, 0]
for k, Cp in enumerate([30, 100, 300, 1000]):
    tt, rr, vv, ca = c0.process_extension(Cp, r0=40, T=1800, dt=10)
    a.plot(tt / 60, rr, color=PAL[k], label=f"{Cp} µM")
    mean_v = (rr[0] - rr[-1]) / (tt[-1] / 60)
    print(f"D source {Cp}: mean v {mean_v:.2f} um/min, final r {rr[-1]:.1f} at {tt[-1]/60:.1f} min")
tt, rr, vv, ca = c0.process_extension(100, r0=40, T=1800, dt=10, bath_ATP=1000,
                                      uniform_bath=not args.legacy_bath)
a.plot(tt / 60, rr, color=TX2, ls="--", label="100 µM + 1 mM bath ATP")
tt, rr, vv, ca = c0.process_extension(100, r0=40, T=1800, dt=10, f_adp=0)
a.plot(tt / 60, rr, color="#7a5195", ls=":", label="100 µM, no ADP (control)")
a.set(xlabel="Time (min)", ylabel="Tip distance to source (µm)", ylim=(0, 42),
      title="D  Process tip with source ADP/ATP = 0.3 or 0")
a.legend(frameon=False, fontsize=8, title="Effective source ATP", title_fontsize=8, loc="lower left")

# E: directed displacement in 30 min, 2.5 uM ATP gradient (g = 0.04)
conds = [("Control", cell(), {}), ("P2X4 KO", cell(w_p2x4=0.0), {}), ("P2Y (Gq) KO", cell(w_p2y=0.0), {}),
         ("P2Y12 KO", cell({"w_p2y12": 0.0}), {}), ("PI3K block", cell({"pi3k_block": 1.0}), {}),
         ("Ca²⁺-free", cell(ext_ca=0.0), dict(cafree=True))]
vals = []
for lab, c, kw in conds:
    t, Y, r = run(c, T=1800, ATP=2.5, g=0.04, **kw); vals.append(r["displacement"][-1])
a = ax[1, 1]
y = np.arange(len(conds))[::-1]
a.barh(y, vals, color=PAL[1], height=0.55)
for yi, v in zip(y, vals):
    a.text(max(v, 0) + 0.3, yi, f"{v:.1f}", va="center", color=TX, fontsize=9)
a.set_yticks(y, [c[0] for c in conds]); a.grid(axis="y", visible=False)
a.set(xlabel="Displacement up the gradient in 30 min (µm)", title="E  Chemotaxis to 2.5 µM ATP, knockouts")
print("E:", dict(zip([c[0] for c in conds], np.round(vals, 1))))

# F: CI time course: adaptation and front desensitization at high dose
a = ax[1, 2]
for k, C in enumerate([0.03, 0.1, 0.3, 1.0]):
    t, Y, r = run(c0, T=1800, ADP=C, g=0.04)
    a.plot((t - 30) / 60, r["CI"], color=PAL[k], label=f"{C:g} µM ADP")
a.axhline(0, color=TX2, lw=.8)
a.set(xlabel="Time in gradient (min)", ylabel="Chemotactic index",
      title="F  Adaptation in a sustained ADP gradient")
a.legend(frameon=False, fontsize=8)

label = "calibrated competitive" if args.calibrated else MP.sensing
fig.supxlabel(f"Simulated with {label} sensing. The motility parameters are provisional.",
              fontsize=8, color=TX2)
fig.savefig(args.out, dpi=140)

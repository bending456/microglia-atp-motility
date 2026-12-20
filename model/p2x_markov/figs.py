import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from p2x_markov import *
m4, m7 = load_calibrated(sys.argv[1]); out = sys.argv[2]
B, O, TX, TX2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TX2, "axes.labelcolor": TX,
    "xtick.color": TX2, "ytick.color": TX2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2})
fig, ax = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
# A dose response
c = np.logspace(-7.5, -1.5, 40)
res = {}
for m, col, nm in [(m4, B, "P2X4"), (m7, O, "P2X7")]:
    y = peak_dose_response(m, c); e, n, top = hill_fit(c, y); res[nm] = (e, n)
    ax[0,0].semilogx(c*1e6, y/y.max(), color=col)
    i = np.argmin(abs(c-e)); ax[0,0].plot(e*1e6, 0.5, "o", ms=8, color=col, mec="white", mew=2)
    ax[0,0].annotate(f"{nm}\nEC50 {e*1e6:.3g} µM, n_H {n:.2f}", (e*1e6, 0.5),
        xytext=(-110 if nm=="P2X4" else 12, 20), textcoords="offset points", color=TX, fontsize=9)
ax[0,0].set(xlabel="ATP (µM)", ylabel="Normalized peak current (2 s application)",
            title="A  Peak dose-response from rest\n(ATP sensitivity differs ~30-fold)")
# B P2X4 paired pulse
prot = [(0.5,100e-6,1e-3),(29.5,100e-6,2e-2),(60,0,5e-2),(0.5,100e-6,1e-3),(29.5,100e-6,2e-2),(20,0,5e-2)]
t,P = m4.simulate(prot); I = current(m4,P)
ax[0,1].plot(t, I, color=B); A = atp_trace(t, prot)
ax[0,1].fill_between(t, I.min()*1.12, I.min()*1.12+ (A>0)*abs(I.min())*0.05, color=TX2, lw=0, alpha=.4, step="mid")
ax[0,1].text(1, I.min()*1.03, "100 µM ATP", color=TX2, fontsize=8)
ax[0,1].set(xlabel="Time (s)", ylabel="Current at −60 mV (pA)", title="B  P2X4: desensitization and slow recovery\n(100 µM, 30 s, 60 s wash, repeat)")
# C P2X7 long + facilitation
prot7 = [(30,1e-3,2e-2),(60,0,5e-2),(2,1e-3,1e-2),(30,0,5e-2)]
t7,P7 = m7.simulate(prot7); I7 = current(m7,P7)
ax[1,0].plot(t7, I7, color=O); A7 = atp_trace(t7, prot7)
ax[1,0].fill_between(t7, I7.min()*1.12, I7.min()*1.12+(A7>0)*abs(I7.min())*0.05, color=TX2, lw=0, alpha=.4, step="mid")
ax[1,0].text(1, I7.min()*1.03, "1 mM ATP", color=TX2, fontsize=8)
ax[1,0].set(xlabel="Time (s)", ylabel="Current at −60 mV (pA)", title="C  P2X7: current growth, slower deactivation,\nfacilitation on re-application")
# D sensitized fraction + Ca flux, repeated pulses
protR = sum([[(2,1e-3,1e-2),(20,0,5e-2)] for _ in range(6)], [])
tR,PR = m7.simulate(protR)
sens = PR[:, [i for i,s in enumerate(m7.states) if s.endswith("_S")]].sum(1)
ax[1,1].plot(tR, sens, color=O)
pk = []
edges = np.cumsum([0]+[s[0] for s in protR])
for k in range(0, len(edges)-1, 2):
    mm = (tR>edges[k])&(tR<=edges[k+1]); pk.append(abs(current(m7,PR[mm])).max())
for k,v in enumerate(pk):
    ax[1,1].text(edges[2*k]+1, sens.max()*1.06, f"{v:.0f} pA", fontsize=8, color=TX2, ha="center")
ax[1,1].set(xlabel="Time (s)", ylabel="Fraction of P2X7 in sensitized tier",
            title="D  P2X7 memory: 1 mM, 2 s pulses every 22 s\n(peak current of each pulse above)")
ax[1,1].set_ylim(0, sens.max()*1.18)
fig.supxlabel( "Simulated with fitted Markov models; several targets are placeholders (see README).",
         fontsize=8, color=TX2, ha="center")
fig.savefig(out, dpi=150)
print(res)

"""Calibrate the Ca2+/IP3 module to Ca2+ imaging features (P2X models fixed).

All targets are placeholders (GUESS) chosen to resemble typical fura-2 responses
of cultured rodent microglia. Replace them with the curated data set
(Find microglial P2X and P2Y calcium data) once it is in the project folder.
"""
import sys, json, dataclasses
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from p2x_markov import load_calibrated
from ca_cascade import MicrogliaCa, CaParams

TARGETS = {  # name: (target, sigma, note)
    "peak_100uM": (0.70, 0.10, "GUESS: peak [Ca]i, 100 uM ATP, 1-2 mM bath Ca"),
    "tpeak_100uM": (4.0, 2.0, "GUESS: time to peak (s)"),
    "peak_1uM": (0.35, 0.08, "GUESS: P2Y-dominated response at 1 uM ATP"),
    "cafree_over_ctrl_100uM": (0.60, 0.12, "GUESS: share of the peak that survives a Ca-free bath (ER release)"),
    "plateau30_100uM": (0.15, 0.04, "GUESS: sustained [Ca]i at 30 s (SOCE + P2X4 residual)"),
    "plateau30_1mM": (0.40, 0.10, "GUESS: sustained [Ca]i at 30 s, 1 mM (P2X7)"),
    "sustained600_1mM": (0.50, 0.15, "GUESS: [Ca]i after 10 min in 1 mM ATP must stay bounded (sub-uM plateau)"),
    "osc_100uM": (0.0, 0.10, "No oscillations in population traces: summed rises after the peak / peak"),
    "osc_10uM": (0.0, 0.10, "Same at 10 uM"),
}
FREE = ["kG", "v_plc", "v_ip3r", "v_pmca", "beta_free", "v_soce", "v_serca", "beta_er", "a2", "k_ip3"]
# Physiological floors: PMCA capacity must be able to clear sustained P2X7 entry.
LOWER = {"v_pmca": 1.0}
PROT = lambda A: [(5, 0.0), (30, A), (60, 0.0)]


def features(cp, m4, m7):
    out = {}
    def run(A, **kw):
        cell = MicrogliaCa(m4, m7, cp=dataclasses.replace(cp, **kw))
        pre = 30.0 if kw.get("ext_ca", 1) == 0 else 0.0
        t, Y, f = cell.simulate(PROT(A), max_step=0.1, pre_equilibrate=pre)
        return t, f["Ca"]
    t, Ca = run(100e-6)
    t100, Ca100 = t, Ca
    out["peak_100uM"] = Ca.max()
    out["tpeak_100uM"] = t[Ca.argmax()] - 5
    out["plateau30_100uM"] = np.interp(34.5, t, Ca)
    _, Ca1 = run(1e-6)
    out["peak_1uM"] = Ca1.max()
    _, Ca0 = run(100e-6, ext_ca=0.0)
    out["cafree_over_ctrl_100uM"] = (Ca0.max() - Ca0[0]) / (Ca.max() - Ca[0])
    t, Cam = run(1e-3)
    out["plateau30_1mM"] = np.interp(34.5, t, Cam)
    out["osc_100uM"] = osc_index(t100, Ca100)
    _, Ca10 = run(10e-6)
    out["osc_10uM"] = osc_index(t, Ca10)
    cell = MicrogliaCa(m4, m7, cp=cp)
    t, Y, f = cell.simulate([(600, 1e-3)], max_step=1.0)
    out["sustained600_1mM"] = f["Ca"][-1]
    return out


def osc_index(t, Ca):
    """Summed upward excursions after the global peak, relative to the peak rise."""
    k = Ca.argmax()
    d = np.diff(Ca[k:])
    return d[d > 0].sum() / max(Ca[k] - Ca[0], 1e-9)


def main(p2x_json, out_json, init_json=None):
    m4, m7 = load_calibrated(p2x_json)
    base = CaParams(**json.load(open(init_json))["params"]) if init_json else CaParams()
    x0 = np.log([getattr(base, k) for k in FREE])
    make = lambda x: dataclasses.replace(base, **{k: float(np.exp(v)) for k, v in zip(FREE, x)})

    def resid(x):
        try:
            f = features(make(x), m4, m7)
        except Exception as e:
            return np.full(len(TARGETS) + len(FREE), 1e2)
        r = [(f[k] - v[0]) / v[1] for k, v in TARGETS.items()]
        return np.array(r + list((x - x0) / 1.5 / np.sqrt(len(FREE))))

    lb = np.array([np.log(LOWER.get(k, 1e-6)) for k in FREE])
    x0 = np.maximum(x0, lb + 1e-3)
    sol = least_squares(resid, x0, diff_step=1e-2, max_nfev=150, x_scale=1.0,
                        bounds=(lb, np.full(len(FREE), np.inf)))
    cp = make(sol.x)
    f = features(cp, m4, m7)
    print(f"cost {sol.cost:.3f}")
    for k, (v, sd, note) in TARGETS.items():
        print(f"  {k:26s} model {f[k]:6.3f} target {v:5.2f} ± {sd}  [{note}]")
    print("  fitted:", {k: float(f'{getattr(cp, k):.4g}') for k in FREE})
    sv = np.linalg.svd(sol.jac[: len(TARGETS)], compute_uv=False)
    print("  Jacobian singular values:", np.array2string(sv, precision=2))
    json.dump(dict(params=dataclasses.asdict(cp), features=f,
                   targets={k: v[0] for k, v in TARGETS.items()}), open(out_json, "w"), indent=2)


if __name__ == "__main__":
    main(*sys.argv[1:4])

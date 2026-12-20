"""Feature-based calibration of the P2X4 and P2X7 Markov models.

Each target is a scalar feature of a simulated voltage-clamp protocol
(V = -60 mV). Parameters are fit in log space with scipy least_squares and a
weak log-normal prior toward the defaults, because some rates are not
identifiable from these features alone (reported in the output).
Targets marked GUESS are placeholders until replaced with Ben's own data.
"""
import sys, json, dataclasses
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from p2x_markov import (P2X4Params, P2X7Params, build_p2x4, build_p2x7,
                        current)

V = -60.0
FAST, SLOW = 1e-3, 2e-2


def _I(m, prot):
    t, P = m.simulate(prot)
    return t, current(m, P, V)


def t_cross(t, y, frac, start, after_peak=False):
    """First time after `start` that |y| crosses frac*|ref|."""
    m = t >= start
    tt, yy = t[m], np.abs(y[m])
    ref = yy.max() if not after_peak else yy[0]
    idx = np.argmax(yy >= frac * ref) if not after_peak else np.argmax(yy <= frac * ref)
    return tt[idx] - start


# ---------------------------------------------------------------- P2X4
P2X4_TARGETS = {  # name: (target, sigma, source)
    "peak10_over_peak100": (0.33, 0.05, "Toulme et al. 2010 via Chun et al. 2019: -125 vs -375 pA"),
    "rise10_90_100uM_s": (0.05, 0.02, "GUESS: tens of ms activation at saturating ATP"),
    "I3s_over_peak_100uM": (0.43, 0.08, "GUESS: desensitization tau ~3 s"),
    "I30s_over_peak_100uM": (0.10, 0.04, "GUESS: 'rapid decay' during 30 s, Toulme"),
    "pp_ratio_60s_wash": (0.40, 0.10, "GUESS: slow recovery from desensitization"),
}
P2X4_FREE = ["kon", "koff", "beta2", "alpha2", "beta3", "alpha3", "d2", "d3", "koff_d", "r"]


def p2x4_features(p):
    m = build_p2x4(p)
    out = {}
    pk = {}
    for A in (10e-6, 100e-6):
        t, I = _I(m, [(0.5, A, FAST), (2.5, A, SLOW)])
        pk[A] = I.min()
    out["peak10_over_peak100"] = pk[10e-6] / pk[100e-6]
    t, I = _I(m, [(0.5, 100e-6, FAST), (29.5, 100e-6, SLOW), (60, 0, SLOW), (1.0, 100e-6, FAST)])
    i1 = t <= 30
    Ipk = I[i1].min()
    tpk = t[i1][I[i1].argmin()]
    r10 = t[np.argmax(np.abs(I) >= 0.1 * abs(Ipk))]
    r90 = t[np.argmax(np.abs(I) >= 0.9 * abs(Ipk))]
    out["rise10_90_100uM_s"] = r90 - r10
    out["I3s_over_peak_100uM"] = np.interp(3.0, t, I) / Ipk
    out["I30s_over_peak_100uM"] = np.interp(30.0, t, I) / Ipk
    out["pp_ratio_60s_wash"] = I[t > 90].min() / Ipk
    return out, Ipk


# ---------------------------------------------------------------- P2X7
P2X7_TARGETS = {
    "I2s_05mM_over_5mM": (0.45, 0.08, "GUESS: naive EC50 ~0.5 mM in physiological divalents (Chessell 0.1-1 mM)"),
    "growth_30s_over_2s_1mM": (2.0, 0.3, "Yan et al. 2010: secondary current growth (sensitization)"),
    "facilitation_2nd_over_1st": (1.6, 0.3, "Yan et al. 2010: repeated application facilitates (value GUESS)"),
    "deact_t50_naive_s": (0.35, 0.15, "GUESS: fast deactivation after first short pulse"),
    "deact_t50_sensitized_s": (2.0, 0.8, "Yan et al. 2010: deactivation slows after sensitization (value GUESS)"),
}
P2X7_FREE = ["koff_N", "koff_S", "beta3_N", "alpha3_N", "alpha3_S", "Lambda0", "lam"]


def p2x7_features(p):
    m = build_p2x7(p)
    out = {}
    _, Ia = _I(m, [(2.0, 0.5e-3, SLOW / 2)])
    _, Ib = _I(m, [(2.0, 5e-3, SLOW / 2)])
    out["I2s_05mM_over_5mM"] = Ia[-1] / Ib[-1]
    # first 2 s pulse + wash: naive deactivation
    t, I = _I(m, [(2.0, 1e-3, SLOW / 2), (5.0, 0, 5e-3)])
    I2 = np.interp(2.0, t, I)
    out["deact_t50_naive_s"] = t_cross(t, I, 0.5, 2.0, after_peak=True)
    # 30 s pulse, deactivation, 60 s wash, second 2 s pulse
    t, I = _I(m, [(30, 1e-3, SLOW), (60, 0, SLOW), (2.0, 1e-3, SLOW / 2)])
    out["growth_30s_over_2s_1mM"] = np.interp(30.0, t, I) / I2
    out["deact_t50_sensitized_s"] = t_cross(t, I, 0.5, 30.0, after_peak=True)
    out["facilitation_2nd_over_1st"] = I[-1] / I2
    return out, I2


# ---------------------------------------------------------------- fitting
def fit(ParamCls, free, feats, targets, prior_sd=1.0):
    base = ParamCls()
    x0 = np.log([getattr(base, k) for k in free])

    def make(x):
        return dataclasses.replace(base, **{k: float(np.exp(v)) for k, v in zip(free, x)})

    def resid(x):
        try:
            f, _ = feats(make(x))
        except Exception:
            return np.full(len(targets) + len(free), 1e3)
        r = [(f[k] - v[0]) / v[1] for k, v in targets.items()]
        r += list((x - x0) / prior_sd / np.sqrt(len(free)))
        return np.array(r)

    sol = least_squares(resid, x0, diff_step=1e-3, max_nfev=400)
    p = make(sol.x)
    # identifiability: singular values of the data-part Jacobian
    J = sol.jac[: len(targets)]
    sv = np.linalg.svd(J, compute_uv=False)
    return p, sol, sv


if __name__ == "__main__":
    results = {}
    for name, cls, free, feats, tg, gname, gtarget in [
        ("P2X4", P2X4Params, P2X4_FREE, p2x4_features, P2X4_TARGETS, "g", -375.0),
        ("P2X7", P2X7Params, P2X7_FREE, p2x7_features, P2X7_TARGETS, None, -100.0),
    ]:
        p, sol, sv = fit(cls, free, feats, tg)
        f, Iref = feats(p)
        # scale conductance to the reference amplitude
        s = gtarget / Iref
        if name == "P2X4":
            p = dataclasses.replace(p, g=p.g * s)
        else:
            p = dataclasses.replace(p, g_N=p.g_N * s, g_S=p.g_S * s)
        f, Iref = feats(p)
        print(f"\n=== {name}: cost {sol.cost:.3f}, Iref {Iref:.1f} pA")
        for k, (v, sd, src) in tg.items():
            print(f"  {k:28s} model {f[k]:7.3f}  target {v:6.3f} ± {sd}  [{src}]")
        print("  fitted:", {k: float(f'{getattr(p, k):.4g}') for k in free})
        print("  Jacobian singular values:", np.array2string(sv, precision=2))
        results[name] = dict(params=dataclasses.asdict(p),
                             features={k: float(v) for k, v in f.items()},
                             targets={k: v[0] for k, v in tg.items()})
    out = sys.argv[1] if len(sys.argv) > 1 else "fitted_params.json"
    json.dump(results, open(out, "w"), indent=2)
    print("saved", out)

"""
Thermodynamically consistent Markov state models of P2X4 and P2X7 receptors.

Design principles
-----------------
1. Mechanistic ligand binding. P2X receptors are trimers with three ATP sites.
   Binding steps carry statistical factors (3,2,1 kon*A on; 1,2,3 koff off), so
   ATP sensitivity lives in kon/koff and in gating efficacy, not in ad hoc
   exponential functions of [ATP].
2. Microscopic reversibility. Every loop in the state graph has a product of
   forward rates equal to the product of reverse rates. One rate per loop is
   *derived*, never free. This keeps parameter fits identifiable and stops
   the model from creating energy at steady state.
3. Linear in ATP. The generator is Q(A) = Q0 + A*Q1, so for piecewise-constant
   ATP protocols the solution is an exact matrix exponential (no stiff ODE
   solver, no step-size error), and steady states are a null-space solve.

Units: time s, concentration M, conductance nS, voltage mV, current pA.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from scipy.linalg import expm, null_space

F = 96485.332  # C/mol


# ----------------------------------------------------------------------------
# Generic CTMC machinery
# ----------------------------------------------------------------------------
class MarkovChannel:
    """Container for a ligand-gated Markov model with Q(A) = Q0 + A*Q1."""

    def __init__(self, states, open_weights):
        self.states = list(states)
        self.idx = {s: i for i, s in enumerate(self.states)}
        n = len(self.states)
        self.Q0 = np.zeros((n, n))
        self.Q1 = np.zeros((n, n))
        self.edges = []  # (i, j, rate, ligand)
        # open_weights: dict state -> relative conductance (0 = closed)
        self.g_rel = np.array([open_weights.get(s, 0.0) for s in self.states])

    def add(self, a, b, kf, kb, ligand_forward=False):
        """Reversible edge a<->b. If ligand_forward, a->b rate is kf*A."""
        i, j = self.idx[a], self.idx[b]
        (self.Q1 if ligand_forward else self.Q0)[i, j] += kf
        self.Q0[j, i] += kb
        self.edges.append((a, b, kf, kb, ligand_forward))

    def finalize(self):
        for Q in (self.Q0, self.Q1):
            np.fill_diagonal(Q, 0.0)
            np.fill_diagonal(Q, -Q.sum(axis=1))
        return self

    # --- analysis -----------------------------------------------------------
    def Q(self, A):
        return self.Q0 + A * self.Q1

    def steady_state(self, A):
        ns = null_space(self.Q(A).T)
        p = ns[:, 0]
        return p / p.sum()

    def check_detailed_balance(self, A=1e-4, tol=1e-9):
        """Return max relative violation of pi_i q_ij = pi_j q_ji."""
        Q = self.Q(A)
        p = self.steady_state(A)
        flux = p[:, None] * Q
        np.fill_diagonal(flux, 0)
        net = np.abs(flux - flux.T)
        return net.max() / max(np.abs(flux).max(), 1e-300)

    def simulate(self, protocol, p0=None, dt=1e-3):
        """protocol: list of (duration_s, ATP_M[, dt_s]). Returns t, P (T x n).
        Exact propagation: P(t+h) = P(t) expm(Q h) within each segment, so the
        output step only sets resolution, never accuracy."""
        p = self.steady_state(0.0) if p0 is None else np.asarray(p0, float)
        ts, Ps, t0 = [0.0], [p.copy()], 0.0
        for seg in protocol:
            dur, A = seg[0], seg[1]
            h0 = seg[2] if len(seg) > 2 else dt
            nstep = max(1, int(round(dur / h0)))
            h = dur / nstep
            M = expm(self.Q(A) * h)
            for _ in range(nstep):
                p = p @ M
                t0 += h
                ts.append(t0)
                Ps.append(p.copy())
        return np.array(ts), np.array(Ps)

    def open_prob(self, P):
        """Conductance-weighted open probability."""
        return P @ self.g_rel


def atp_trace(t, protocol):
    edges = np.cumsum([0] + [seg[0] for seg in protocol])
    A = np.zeros_like(t)
    for k, a in enumerate(seg[1] for seg in protocol):
        A[(t > edges[k]) & (t <= edges[k + 1])] = a
    return A


# ----------------------------------------------------------------------------
# P2X4: binding + gating + desensitization (Zemkova-like topology)
#
#   C0 =3k= C1 =2k= C2 =k= C3            closed, n ATP bound
#                    ||      ||
#                    O2 ==== O3          open (2 or 3 bound)
#                    ||      ||
#   D0 === D1 ===== D2 ==== D3           desensitized (ATP trapped: slow koff_d)
#    \\________________________ C0       slow recovery D0 <-> C0
# ----------------------------------------------------------------------------
@dataclass
class P2X4Params:
    kon: float = 2.0e6        # M^-1 s^-1, per site, closed
    koff: float = 25.0        # s^-1, per site, closed (Kd_closed = 12.5 uM)
    beta2: float = 15.0       # s^-1 C2->O2
    alpha2: float = 60.0      # s^-1 O2->C2
    beta3: float = 300.0      # s^-1 C3->O3
    alpha3: float = 30.0      # s^-1 O3->C3
    kon_o: float = 2.0e6      # M^-1 s^-1 O2->O3 (koff_o derived)
    d2: float = 0.15          # s^-1 O2->D2
    d3: float = 0.6           # s^-1 O3->D3
    dr3: float = 0.02         # s^-1 D3->O3 (dr2 derived)
    kon_d: float = 2.0e6      # M^-1 s^-1 desensitized binding
    koff_d: float = 0.5       # s^-1 desensitized unbinding (ATP trapping)
    r: float = 0.05           # s^-1 D0->C0 recovery (C0->D0 derived)
    g: float = 30.0           # nS whole-cell max conductance (scaled to microglia)
    Pf: float = 0.11          # fractional Ca2+ current (Egan & Khakh 2004)
    E_rev: float = 0.0        # mV

    def derived(self):
        Kc = self.kon / self.koff
        E2, E3 = self.beta2 / self.alpha2, self.beta3 / self.alpha3
        # loop C2-C3-O3-O2: Kc*E3 = E2*Ko  ->  Ko = Kc*E3/E2
        Ko = Kc * E3 / E2
        koff_o = self.kon_o / Ko
        # loop O2-O3-D3-D2: Ko*(d3/dr3) = (d2/dr2)*Kd
        Kd = self.kon_d / self.koff_d
        dr2 = self.d2 * Kd * self.dr3 / (Ko * self.d3)
        # loop C0..C2-O2-D2-D1-D0-C0 : Kc^2 * E2 * (d2/dr2) = Kd^2 * (rC/r)
        #   where rC = C0->D0 rate
        rC = self.r * Kc**2 * E2 * (self.d2 / dr2) / Kd**2
        return dict(koff_o=koff_o, dr2=dr2, rC=rC)


def build_p2x4(p: P2X4Params = P2X4Params()):
    d = p.derived()
    S = ["C0", "C1", "C2", "C3", "O2", "O3", "D0", "D1", "D2", "D3"]
    m = MarkovChannel(S, {"O2": 1.0, "O3": 1.0})
    m.add("C0", "C1", 3 * p.kon, 1 * p.koff, True)
    m.add("C1", "C2", 2 * p.kon, 2 * p.koff, True)
    m.add("C2", "C3", 1 * p.kon, 3 * p.koff, True)
    m.add("C2", "O2", p.beta2, p.alpha2)
    m.add("C3", "O3", p.beta3, p.alpha3)
    m.add("O2", "O3", 1 * p.kon_o, 3 * d["koff_o"], True)
    m.add("O2", "D2", p.d2, d["dr2"])
    m.add("O3", "D3", p.d3, p.dr3)
    m.add("D0", "D1", 3 * p.kon_d, 1 * p.koff_d, True)
    m.add("D1", "D2", 2 * p.kon_d, 2 * p.koff_d, True)
    m.add("D2", "D3", 1 * p.kon_d, 3 * p.koff_d, True)
    m.add("D0", "C0", p.r, d["rC"])
    m.params = p
    return m.finalize()


# ----------------------------------------------------------------------------
# P2X7: two-tier (naive N / sensitized S) model, Yan et al. 2010 concept,
# rebuilt so that sensitization is *driven by binding energy*:
#
#   tier N:  C0 =3k= C1 =2k= C2 =k= C3 ;  C2<->O2, C3<->O3, O2<->O3
#   tier S:  same topology, higher affinity (K_S > K_N), larger conductance
#   vertical Xn_N <-> Xn_S for every state X with
#        Lambda(Cn) = Lambda0 * (K_S/K_N)^n,  Lambda(On) = Lambda(Cn)*E_S,n/E_N,n
#   Rates use a Bronsted split: up = lam*Lambda^phi, down = lam*Lambda^(phi-1).
#   Lambda0 << 1 keeps resting receptors naive; ATP binding pulls them to S,
#   and slow return gives use-dependent facilitation with memory.
# No desensitization (P2X7 does not desensitize appreciably).
# ----------------------------------------------------------------------------
@dataclass
class P2X7Params:
    kon_N: float = 3.0e4      # M^-1 s^-1 naive binding
    koff_N: float = 40.0      # s^-1  (Kd_N = 1.3 mM)
    kon_S: float = 3.0e4      # M^-1 s^-1 sensitized binding
    koff_S: float = 4.0       # s^-1  (Kd_S = 0.13 mM)
    beta2_N: float = 20.0
    alpha2_N: float = 100.0
    beta3_N: float = 200.0
    alpha3_N: float = 20.0
    beta2_S: float = 20.0
    alpha2_S: float = 20.0
    beta3_S: float = 200.0
    alpha3_S: float = 4.0
    kon_oN: float = 3.0e4
    kon_oS: float = 3.0e4
    Lambda0: float = 2e-3     # resting S/N equilibrium constant
    lam: float = 0.01         # s^-1 S->N relaxation rate (memory ~ 1/lam)
    phi: float = 1.0          # Bronsted coefficient: 1 = return to naive at a
                              # state-independent rate lam (slow memory)
    g_N: float = 10.0         # nS (naive pore)
    g_S: float = 30.0         # nS (sensitized/"dilated"; Yan g34/g12 = 3)
    Pf: float = 0.046         # fractional Ca2+ current (Egan & Khakh 2004)
    E_rev: float = 0.0


def build_p2x7(p: P2X7Params = P2X7Params()):
    tiers = {}
    for T in ("N", "S"):
        kon, koff = getattr(p, f"kon_{T}"), getattr(p, f"koff_{T}")
        b2, a2 = getattr(p, f"beta2_{T}"), getattr(p, f"alpha2_{T}")
        b3, a3 = getattr(p, f"beta3_{T}"), getattr(p, f"alpha3_{T}")
        Kc, E2, E3 = kon / koff, b2 / a2, b3 / a3
        Ko = Kc * E3 / E2
        tiers[T] = dict(kon=kon, koff=koff, b2=b2, a2=a2, b3=b3, a3=a3,
                        Kc=Kc, E2=E2, E3=E3, kon_o=getattr(p, f"kon_o{T}"),
                        koff_o=getattr(p, f"kon_o{T}") / Ko)
    S = [f"{x}_{T}" for T in ("N", "S") for x in ("C0", "C1", "C2", "C3", "O2", "O3")]
    gmax = max(p.g_N, p.g_S)
    m = MarkovChannel(S, {"O2_N": p.g_N / gmax, "O3_N": p.g_N / gmax,
                          "O2_S": p.g_S / gmax, "O3_S": p.g_S / gmax})
    for T, t in tiers.items():
        m.add(f"C0_{T}", f"C1_{T}", 3 * t["kon"], 1 * t["koff"], True)
        m.add(f"C1_{T}", f"C2_{T}", 2 * t["kon"], 2 * t["koff"], True)
        m.add(f"C2_{T}", f"C3_{T}", 1 * t["kon"], 3 * t["koff"], True)
        m.add(f"C2_{T}", f"O2_{T}", t["b2"], t["a2"])
        m.add(f"C3_{T}", f"O3_{T}", t["b3"], t["a3"])
        m.add(f"O2_{T}", f"O3_{T}", 1 * t["kon_o"], 3 * t["koff_o"], True)
    N, Sx = tiers["N"], tiers["S"]
    ratio = Sx["Kc"] / N["Kc"]
    Lam = {f"C{n}": p.Lambda0 * ratio**n for n in range(4)}
    Lam["O2"] = Lam["C2"] * Sx["E2"] / N["E2"]
    Lam["O3"] = Lam["C3"] * Sx["E3"] / N["E3"]
    for x, L in Lam.items():
        m.add(f"{x}_N", f"{x}_S", p.lam * L**p.phi, p.lam * L**(p.phi - 1))
    m.params = p
    m.gmax = gmax
    return m.finalize()


# ----------------------------------------------------------------------------
# Currents and Ca2+ flux
# ----------------------------------------------------------------------------
def current(model, P, V=-60.0):
    """Whole-cell current in pA (inward negative)."""
    p = model.params
    gmax = getattr(model, "gmax", getattr(p, "g", None))
    return gmax * model.open_prob(P) * (V - p.E_rev)  # nS*mV = pA


def ca_influx(model, I_pA):
    """Ca2+ influx in amol/s (1e-18 mol/s) from fractional Ca current Pf."""
    return -model.params.Pf * I_pA * 1e-12 / (2 * F) * 1e18


def load_calibrated(path="fitted_params.json"):
    """Build both models from a calibrate.py output file."""
    import json
    with open(path, encoding="utf-8") as stream:
        d = json.load(stream)
    return (build_p2x4(P2X4Params(**d["P2X4"]["params"])),
            build_p2x7(P2X7Params(**d["P2X7"]["params"])))


def peak_dose_response(model, concs, dur=2.0, V=-60.0):
    """Peak |current| for a single application from rest at each [ATP]."""
    out = []
    for A in concs:
        _, P = model.simulate([(min(dur, 0.5), A, 1e-3), (max(dur - 0.5, 0), A, 1e-2)])
        out.append(np.abs(current(model, P, V)).max())
    return np.array(out)


def hill_fit(concs, y):
    """Return EC50, Hill n, Imax for a Hill fit in log space."""
    from scipy.optimize import curve_fit
    f = lambda lc, le, n, top: top / (1 + 10 ** (n * (le - lc)))
    lc = np.log10(concs)
    (le, n, top), _ = curve_fit(f, lc, y, p0=[lc[np.argmin(abs(y - y.max() / 2))], 1.5, y.max()])
    return 10 ** le, n, top

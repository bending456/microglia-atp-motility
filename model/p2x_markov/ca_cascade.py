"""
Whole-cell microglial Ca2+ model driven by extracellular ATP.

Pathways
--------
1. Ionotropic: P2X4 and P2X7 Markov models (p2x_markov.py). The Ca2+ part of
   each current (fractional Ca2+ current Pf) enters the cytosol.
2. Metabotropic: ATP -> P2Y (Gq-coupled; P2Y1/P2Y2/P2Y6 class) -> G-protein
   -> PLC -> IP3 -> IP3 receptor -> ER Ca2+ release (Li-Rinzel IP3R).
   The P2Y receptor is a 4-state Markov model with agonist-dependent
   desensitization (GRK/arrestin), driven out of detailed balance.
3. Ca2+ handling: SERCA uptake, ER leak, PMCA extrusion, store-operated entry
   (SOCE, STIM/Orai) activated by ER depletion, and a constant PM leak chosen so
   the resting state is an exact steady state at Ca_rest.

The receptor states are linear in ATP; the Ca2+/IP3 part is nonlinear. The full
system is integrated with an implicit BDF solver, segment by segment over the
piecewise-constant ATP protocol (no discontinuities inside a solver step).

Units: uM, s. Parameters marked GUESS are placeholders to be calibrated against
microglial Ca2+ imaging data.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import numpy as np
from scipy.integrate import solve_ivp

from p2x_markov import MarkovChannel, current, F


# ----------------------------------------------------------------------------
# P2Y (Gq) receptor, one orthosteric site:
#
#     R--kon*A-->  RA        RA = active (drives Gq)
#     |  <--koff---   |
#   rec|              | des
#     Rd <--koff_d--  RAd      desensitized (phosphorylated / arrestin-bound)
#        --kon*A-->
# Unlike the P2X models, this cycle is deliberately NOT detailed-balanced:
# GPCR desensitization (GRK phosphorylation) and resensitization (phosphatase)
# are driven by cellular ATP hydrolysis, so the cycle carries a net flux.
# Forcing detailed balance would leave most receptors desensitized at rest.
# ----------------------------------------------------------------------------
@dataclass
class P2YParams:
    kon: float = 5.0e6        # M^-1 s^-1  (Kd = 1 uM: P2Y2 ATP EC50 ~0.1-3 uM) GUESS
    koff: float = 5.0         # s^-1
    des: float = 0.1          # s^-1 RA -> RAd (GRK desensitization, tau ~10 s) GUESS
    des_r: float = 1e-3       # s^-1 RAd -> RA
    kon_d: float = 5.0e6      # M^-1 s^-1
    koff_d: float = 0.5       # s^-1 (arrestin-bound receptors hold agonist)
    rec: float = 0.01         # s^-1 Rd -> R (resensitization, ~minutes) GUESS
    rec_rev: float = 1e-4     # s^-1 R -> Rd (basal, agonist-free)


def build_p2y(p: P2YParams = P2YParams()):
    rec_rev = p.rec_rev
    m = MarkovChannel(["R", "RA", "RAd", "Rd"], {"RA": 1.0})
    m.add("R", "RA", p.kon, p.koff, True)
    m.add("RA", "RAd", p.des, p.des_r)
    m.add("Rd", "RAd", p.kon_d, p.koff_d, True)
    m.add("Rd", "R", p.rec, rec_rev)
    m.params = p
    return m.finalize()


# ----------------------------------------------------------------------------
# Ca2+ / IP3 parameters
# ----------------------------------------------------------------------------
@dataclass
class CaParams:
    # G protein and PLC/IP3
    kG: float = 2.0           # s^-1 G activation per active receptor     GUESS
    kGoff: float = 1.0        # s^-1 GTP hydrolysis (RGS-accelerated)       GUESS
    v_plc: float = 1.0        # uM/s max IP3 production                   GUESS
    K_plc_ca: float = 0.3     # uM, Ca2+ facilitation of PLCbeta            GUESS
    k_ip3: float = 0.2        # s^-1 IP3 degradation (IP3 lifetime ~5 s)
    IP3_rest: float = 0.01    # uM
    # Li-Rinzel IP3R (Li & Rinzel 1994; De Young-Keizer reduction)
    v_ip3r: float = 6.0       # s^-1
    d1: float = 0.13
    d2: float = 1.049
    d3: float = 0.9434
    d5: float = 0.08234
    a2: float = 0.2
    v_erleak: float = 0.11    # s^-1
    c1: float = 0.185         # V_ER / V_cyt
    # Internal exchange J is in free cytosolic uM/s. With c1 = V_ER/V_cyt,
    # d(Ca + c1 * CaER / beta_er)/dt equals the net membrane flux.
    # Under constant linear buffering, beta_er = f_ER/f_cyt for incremental
    # free fractions f. The fit identifies no absolute ER buffer fraction.
    beta_er: float = 0.1      # effective relative ER transfer coefficient  GUESS
    # SERCA
    v_serca: float = 0.9      # uM/s
    K_serca: float = 0.1      # uM
    # Plasma membrane
    v_pmca: float = 6.0       # uM/s                                       GUESS
    K_pmca: float = 0.3       # uM
    v_soce: float = 0.5       # uM/s max store-operated entry               GUESS
    K_soce: float = 2.0       # uM (ER Ca at half activation; rest ER ~3.3)  GUESS
    n_soce: float = 4.0
    tau_soce: float = 20.0    # s STIM1 puncta formation                    GUESS
    Ca_rest: float = 0.08     # uM, target resting cytosolic Ca2+
    # Converting P2X Ca current to free Ca rise
    vol_pL: float = 0.75      # cytosolic volume of a microglial soma        GUESS
    beta_free: float = 0.01   # P2X current gain, f_cyt with linear buffers  GUESS
    # receptor densities (scale of each pathway; 0 = knock out / block)
    w_p2x4: float = 1.0
    w_p2x7: float = 1.0
    w_p2y: float = 1.0
    ext_ca: float = 1.0       # 0 = Ca-free bath (no P2X Ca entry, no SOCE)
    serca_block: float = 0.0  # 1 = thapsigargin


class MicrogliaCa:
    """Couples P2X4, P2X7, P2Y receptor Markov models to a Ca2+/IP3 model."""

    def __init__(self, p2x4, p2x7, p2y=None, cp: CaParams = CaParams(), V=-60.0):
        self.m4, self.m7 = p2x4, p2x7
        self.my = p2y if p2y is not None else build_p2y()
        self.cp, self.V = cp, V
        self.n4, self.n7, self.ny = len(p2x4.states), len(p2x7.states), len(self.my.states)
        o = np.cumsum([0, self.n4, self.n7, self.ny])
        self.sl4, self.sl7, self.sly = slice(o[0], o[1]), slice(o[1], o[2]), slice(o[2], o[3])
        self.iG, self.iIP3, self.iCa, self.iER, self.ih, self.iS = o[3] + np.arange(6)
        self.N = o[3] + 6
        self._rest()

    # ------------------------------------------------------------------ fluxes
    def _ip3r(self, IP3, Ca, CaER, h):
        c = self.cp
        m = IP3 / (IP3 + c.d1)
        n = Ca / (Ca + c.d5)
        return c.v_ip3r * (m * n * h) ** 3 * (CaER - Ca)

    def _h_inf(self, IP3, Ca):
        c = self.cp
        Q2 = c.d2 * (IP3 + c.d1) / (IP3 + c.d3)
        return Q2 / (Q2 + Ca)

    def _serca(self, Ca, *, unblocked=False):
        c = self.cp
        active = 1.0 if unblocked else 1 - c.serca_block
        return active * c.v_serca * Ca**2 / (c.K_serca**2 + Ca**2)

    def _pmca(self, Ca):
        c = self.cp
        return c.v_pmca * Ca**2 / (c.K_pmca**2 + Ca**2)

    def _s_inf(self, CaER):
        c = self.cp
        return c.K_soce**c.n_soce / (c.K_soce**c.n_soce + CaER**c.n_soce)

    def p2x_ca_flux(self, P4, P7):
        """Free Ca2+ entry (uM/s) from P2X4 and P2X7 at holding potential V."""
        c = self.cp
        conv = 1e6 / (2 * F * c.vol_pL * 1e-12) * c.beta_free * c.ext_ca  # pA*1e-12 -> uM/s
        I4 = current(self.m4, P4, self.V) * c.w_p2x4
        I7 = current(self.m7, P7, self.V) * c.w_p2x7
        return (-self.m4.params.Pf * I4 * 1e-12 * conv,
                -self.m7.params.Pf * I7 * 1e-12 * conv)

    # ------------------------------------------------------------------ rest
    def _rest(self):
        """Initialize stores and membrane leak before acute SERCA inhibition.

        Blockade starts with the first integration step, including any
        pre-incubation. Only the untreated cell is at equilibrium here.
        """
        c = self.cp
        Ca, IP3 = c.Ca_rest, c.IP3_rest
        h = self._h_inf(IP3, Ca)
        m3 = c.v_ip3r * ((IP3 / (IP3 + c.d1)) * (Ca / (Ca + c.d5)) * h) ** 3
        CaER = Ca + self._serca(Ca, unblocked=True) / (m3 + c.v_erleak)
        s = self._s_inf(CaER)
        self.J_pmleak = self._pmca(Ca) - c.ext_ca * c.v_soce * s
        y = np.zeros(self.N)
        y[self.sl4] = self.m4.steady_state(0.0)
        y[self.sl7] = self.m7.steady_state(0.0)
        y[self.sly] = self.my.steady_state(0.0)
        y[self.iG], y[self.iIP3], y[self.iCa], y[self.iER] = 0.0, IP3, Ca, CaER
        y[self.ih], y[self.iS] = h, s
        self.y_rest = y

    # ------------------------------------------------------------------ RHS
    def rhs(self, t, y, A):
        c = self.cp
        dy = np.empty_like(y)
        P4, P7, PY = y[self.sl4], y[self.sl7], y[self.sly]
        dy[self.sl4] = P4 @ self.m4.Q(A)
        dy[self.sl7] = P7 @ self.m7.Q(A)
        dy[self.sly] = PY @ self.my.Q(A)
        G, IP3, Ca, CaER, h, s = y[self.iG:]
        Ca = max(Ca, 1e-6)
        RA = PY[self.my.idx["RA"]] * c.w_p2y
        dy[self.iG] = c.kG * RA * (1 - G) - c.kGoff * G
        dy[self.iIP3] = c.v_plc * G * Ca / (Ca + c.K_plc_ca) - c.k_ip3 * (IP3 - c.IP3_rest)
        Jrel = self._ip3r(IP3, Ca, CaER, h)
        Jleak = c.v_erleak * (CaER - Ca)
        Jserca = self._serca(Ca)
        J4, J7 = self.p2x_ca_flux(P4, P7)
        Jsoce = c.ext_ca * c.v_soce * s
        dy[self.iCa] = Jrel + Jleak - Jserca + J4 + J7 + Jsoce + self.J_pmleak * (c.ext_ca > 0) - self._pmca(Ca)
        dy[self.iER] = c.beta_er * (Jserca - Jrel - Jleak) / c.c1
        dy[self.ih] = c.a2 * (c.d2 * (IP3 + c.d1) / (IP3 + c.d3) * (1 - h) - Ca * h)
        dy[self.iS] = (self._s_inf(CaER) - s) / c.tau_soce
        return dy

    def simulate(self, protocol, y0=None, max_step=0.05, pre_equilibrate=0.0):
        """protocol: list of (duration_s, ATP_M). Returns t, Y and a flux dict."""
        y = self.y_rest.copy() if y0 is None else np.array(y0, float)
        if pre_equilibrate > 0:  # e.g. thapsigargin pre-incubation
            sol = solve_ivp(self.rhs, (0, pre_equilibrate), y, args=(0.0,), method="BDF",
                            rtol=1e-6, atol=1e-9)
            if not sol.success:
                raise RuntimeError(f"Ca pre-incubation failed at t={sol.t[-1]:g} s: {sol.message}")
            y = sol.y[:, -1]
        ts, Ys, t0 = [], [], 0.0
        for dur, A in protocol:
            sol = solve_ivp(self.rhs, (t0, t0 + dur), y, args=(A,), method="BDF",
                            rtol=1e-6, atol=1e-9, max_step=max_step, dense_output=False)
            if not sol.success:
                raise RuntimeError(f"Ca protocol failed at t={sol.t[-1]:g} s: {sol.message}")
            ts.append(sol.t if not ts else sol.t[1:])
            Ys.append(sol.y.T if not Ys else sol.y.T[1:])
            y, t0 = sol.y[:, -1], t0 + dur
        t, Y = np.concatenate(ts), np.vstack(Ys)
        return t, Y, self.fluxes(Y)

    def fluxes(self, Y):
        c = self.cp
        J4, J7 = self.p2x_ca_flux(Y[:, self.sl4], Y[:, self.sl7])
        Ca, CaER = Y[:, self.iCa], Y[:, self.iER]
        return dict(
            P2X4=J4, P2X7=J7,
            ER_release=self._ip3r(Y[:, self.iIP3], Ca, CaER, Y[:, self.ih]) + c.v_erleak * (CaER - Ca) - self._serca(Ca),
            SOCE=c.ext_ca * c.v_soce * Y[:, self.iS],
            PMCA=-self._pmca(Ca),
            Ca=Ca, CaER=CaER, IP3=Y[:, self.iIP3],
        )


def variant(cp: CaParams, **kw):
    return dataclasses.replace(cp, **kw)

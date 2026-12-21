"""
Microglial ATP -> Ca2+ -> migration model (v0.1, 2026-12-18).

Extends the whole-cell Ca2+ model (vendor/ca_cascade.py, a pinned copy of
p2x_markov/ca_cascade.py v0.2) with the Gi-coupled P2Y12 pathway and three
motility readouts.

Pathways added
--------------
1. Extracellular nucleotides. ATP and ADP are state variables (uM). CD39
   (NTPDase1) hydrolyses ATP -> ADP -> AMP with Michaelis-Menten kinetics.
   A protocol segment either clamps them (perfusion / pipette) or sets them
   once and lets them decay (static bath).
2. P2Y12 (Gi). The same 4-state receptor scheme as the Gq P2Y (R, RA, RAd, Rd),
   with ADP as the main agonist and ATP as a weak one. Two copies of the
   receptor model sit at the FRONT and BACK of the cell. They see
   C*(1 +/- g/2), where g is the relative concentration difference across the
   cell (g = L * |grad C| / C).
3. Gi -> PI3K, with gradient sensing by local excitation / global inhibition
   (LEGI; Levchenko & Iglesias 2002). Front and back Gi activate PI3K locally.
   The optional competitive model redistributes this drive according to
   occupancy of receptors that are still able to signal (see below).
   A slow global inhibitor I (PTEN-like) tracks mean Gi. PIP3 at front and
   back therefore reports the *difference* in stimulation, and adapts to the
   uniform part. PI3K is partly Ca2+-facilitated (Ohsawa et al. 2007: P2X4 Ca2+
   influx is needed for ATP-induced Akt activation and chemotaxis).
4. Gi-beta/gamma -> PLCbeta. Adds to IP3 production in the Ca2+ model, so ADP
   raises Ca2+ through P2Y12, as in Jairaman et al. 2022 (blocked by PSB0739).
5. Akt. Activated by mean PIP3 (Ohsawa et al. 2007; Irino et al. 2008).
6. Ca2+ -> calmodulin -> MLCK -> myosin II (contractility, first-order lag).

Readouts
--------
speed  (um/min) = (v_basal + v_max * Akt) * (m0 + (1-m0) MLC/MLC_rest)  (chemokinesis;
                  Ca-free bath lowers MLC, so speed falls, as in Jairaman 2022)
CI     (-1..1)  = tanh(kappa * polarity),
                  polarity = (PIP3_f - PIP3_b)/(PIP3_f + PIP3_b + 2 p_noise).
                  p_noise is a detection floor (stands in for receptor-binding noise,
                  Berg-Purcell), so very shallow absolute signals cannot polarize.
v_proc (um/min) = v_proc_max * max(polarity, 0) / (max(polarity, 0) + K_pol)
                  Process extension toward the source. It depends on P2Y12
                  polarity and not directly on Ca2+, because process velocity
                  in slices is unchanged by bath Ca2+ (Eyo et al. 2015).
Directed displacement = integral of speed * CI dt.

Everything marked GUESS is a placeholder for calibration.
Units: uM for Ca2+, IP3 and nucleotides, s for time; speeds are um/min.
"""
from __future__ import annotations

import os, sys, json, dataclasses
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "vendor"))
from p2x_markov import MarkovChannel, load_calibrated          # noqa: E402
from ca_cascade import MicrogliaCa, CaParams                     # noqa: E402


@dataclass
class MigParams:
    # --- CD39 (NTPDase1); Kukulski et al. 2005 style kinetics ------------------
    V_atpase: float = 0.05     # uM/s, ATP -> ADP (culture-volume scale)    GUESS
    Km_atp: float = 17.0       # uM
    V_adpase: float = 0.04     # uM/s, ADP -> AMP                           GUESS
    Km_adp: float = 22.0       # uM
    # --- P2Y12 receptor (agonist = ADP + atp_rel*ATP) ---------------------------
    kon: float = 2.0e6         # M^-1 s^-1; Kd = koff/kon = 0.5 uM ADP       GUESS (Jairaman EC50 0.65 uM)
    koff: float = 1.0          # s^-1
    atp_rel: float = 0.01      # ATP potency relative to ADP at P2Y12 (ATP is a weak
                               # partial agonist / antagonist at P2Y12)   GUESS
    des: float = 0.01          # s^-1 RA -> RAd (internalization, ~2 min)  GUESS
    des_r: float = 1e-3
    kon_d: float = 2.0e6
    koff_d: float = 0.1
    rec: float = 0.003         # s^-1 resensitization (~5 min)             GUESS
    rec_rev: float = 1e-5
    # --- Gi ---------------------------------------------------------------------
    kGi: float = 1.0           # s^-1 per active receptor                  GUESS
    kGioff: float = 1.0        # s^-1 (RGS)                                GUESS
    w_gi_plc: float = 3.0      # Gbg -> PLCbeta, relative to Gq-G          GUESS
    # --- LEGI / PI3K / PIP3 -----------------------------------------------------
    k_pi3k: float = 0.05       # s^-1                                      GUESS
    k_pten: float = 0.1        # s^-1                                      GUESS
    i0: float = 0.2            # basal inhibitor (sets chemokinesis dose range)  GUESS
    tau_I: float = 60.0        # s, global inhibitor                       GUESS
    f0_ca: float = 0.7         # Ca-independent share of PI3K activation   GUESS (Chun 2023 fit ~0.9)
    K_ca_pi3k: float = 0.3     # uM
    n_ca_pi3k: float = 2.0
    # --- Akt ---------------------------------------------------------------------
    k_akt: float = 0.02        # s^-1 (pAkt peaks 5-10 min, Ohsawa 2004/2007)  GUESS
    k_akt_off: float = 0.005   # s^-1                                      GUESS
    # --- Ca -> CaM -> MLCK -> myosin II -----------------------------------------
    K_mlck: float = 0.06       # uM (CaM-MLCK half-active near rest)      GUESS
    n_mlck: float = 2.0
    tau_mlc: float = 10.0      # s
    m0_motor: float = 0.5      # Ca-independent share of motor activity (ROCK)  GUESS
    # --- readouts ---------------------------------------------------------------
    v_basal: float = 2.0       # um/min random motility                    GUESS (Jairaman Fig 4 source data)
    v_max: float = 4.0         # um/min extra speed at Akt = 1             GUESS
    kappa: float = 30.0        # polarity amplification                    GUESS
    p_noise: float = 0.05      # PIP3 noise floor (receptor/ligand noise)  GUESS
    v_proc_max: float = 3.0    # um/min, process tip                       GUESS (Eyo 2015: 1.2-1.7 slice, 2-4 in vivo)
    K_pol: float = 0.05        #                                           GUESS
    # --- switches -----------------------------------------------------------------
    w_p2y12: float = 1.0       # 0 = P2Y12 KO / PSB0739 / clopidogrel
    pi3k_block: float = 0.0    # 1 = LY294002 / wortmannin
    # Optional spatial amplification at the Gi -> PI3K step. Use
    # calibrated_params() for the separate v0.6 fit.
    sensing: str = "local"     # v0.4.1 local drive, or "competitive"
    sensing_half: float = 0.2  # occupancy where weight doubles from its floor
    sensing_power: float = 2.0
    expression_power: float = 0.0  # 0 keeps the v0.5.0 expression-independent weight

    def __post_init__(self):
        if self.sensing not in ("local", "competitive"):
            raise ValueError("Unknown P2Y12 sensing mode")
        if not 0 < self.sensing_half <= 1:
            raise ValueError("sensing_half must be in (0, 1]")
        if not np.isfinite(self.sensing_power) or self.sensing_power < 1:
            raise ValueError("sensing_power must be finite and >= 1")
        if not np.isfinite(self.expression_power) or self.expression_power < 0:
            raise ValueError("expression_power must be finite and >= 0")


def calibrated_params(**overrides):
    """Return the frozen v0.6 competitive preset with optional perturbations."""
    with open(os.path.join(HERE, "sensing_fit.json"), encoding="utf-8") as f:
        fit = json.load(f)
    return dataclasses.replace(MigParams(**fit), **overrides)


def tip_speed_params(**overrides):
    """Opt in to the isolated radial tip motor calibration on v0.6 sensing.

    Doubling both coefficients preserves the slope at zero polarity.
    Only the v_proc readout and the resulting moving-tip trajectory change.
    See tools/fit_tip_speed.py for the capacity constraint and comparisons.
    """
    return dataclasses.replace(calibrated_params(v_proc_max=6., K_pol=.10), **overrides)


def _occupancy_weight(P, mp):
    """Relative gain from occupancy among available receptors [R, RA, RAd, Rd].

    Use only the signalling-competent pool. Clamp roundoff in the stiff
    solver and let gain fall back to its floor if this pool disappears.
    """
    r, ra = np.maximum(P[..., 0], 0.), np.maximum(P[..., 1], 0.)
    q = ra / np.maximum(r + ra, 1e-9)
    return mp.sensing_half ** mp.sensing_power + q ** mp.sensing_power


def compartment_excitation(P, Gi, mp, expression=1.):
    """PI3K drive per compartment, conserving the Gi budget of each cell.

    Gi has shape (..., compartments), P adds the four receptor states.
    Competition weights existing Gi without activating silent compartments.
    The optional expression input is the cell-wide relative P2Y12 abundance
    (shape (..., 1)), not the density of a specific tip. Two-pole models
    lack expression dynamics and use the surveillant reference abundance 1.
    """
    if mp.sensing == "local":
        return Gi
    available = np.maximum(Gi, 0.)
    raw = available * _occupancy_weight(P, mp)
    total = raw.sum(axis=-1, keepdims=True)
    scale = np.divide(available.sum(axis=-1, keepdims=True), total,
                      out=np.zeros_like(total), where=total > 0.)
    competitive = raw * scale
    if mp.expression_power:
        # One fraction of each cell's budget can be redistributed. The
        # rest remains local. Existing e12 and localization still set Gi.
        fraction = np.clip(expression, 0., 1.) ** mp.expression_power
        return (1.-fraction) * available + fraction * competitive
    return competitive


def pole_excitation(Pf, Pb, gf, gb, mp):
    """Two-pole form of compartment_excitation for single and batched cells."""
    if mp.sensing == "local":
        return gf, gb
    gf, gb = np.maximum(gf, 0.), np.maximum(gb, 0.)
    wf, wb = _occupancy_weight(Pf, mp), _occupancy_weight(Pb, mp)
    total = gf * wf + gb * wb
    scale = (gf + gb) / np.where(total > 0., total, 1.)
    return gf * wf * scale, gb * wb * scale


def build_p2y12(mp: MigParams):
    m = MarkovChannel(["R", "RA", "RAd", "Rd"], {"RA": 1.0})
    m.add("R", "RA", mp.kon, mp.koff, True)
    m.add("RA", "RAd", mp.des, mp.des_r)
    m.add("Rd", "RAd", mp.kon_d, mp.koff_d, True)
    m.add("Rd", "R", mp.rec, mp.rec_rev)
    return m.finalize()


class MicrogliaMigration(MicrogliaCa):
    """MicrogliaCa + extracellular nucleotides + P2Y12/Gi/LEGI/PI3K/Akt + MLC."""

    EXTRA = ["ATP", "ADP", "Gi_f", "Gi_b", "I", "PIP3_f", "PIP3_b", "Akt", "MLC"]

    def __init__(self, p2x4, p2x7, cp: CaParams = CaParams(), mp: MigParams = MigParams(), V=-60.0):
        self.mp = mp
        self.m12 = build_p2y12(mp)
        super().__init__(p2x4, p2x7, cp=cp, V=V)
        self.Nca = self.N
        n12 = len(self.m12.states)
        self.sl12f = slice(self.Nca, self.Nca + n12)
        self.sl12b = slice(self.Nca + n12, self.Nca + 2 * n12)
        base = self.Nca + 2 * n12
        self.ix = {k: base + i for i, k in enumerate(self.EXTRA)}
        self.N = base + len(self.EXTRA)
        self.i_RA = self.m12.idx["RA"]
        y = np.zeros(self.N)
        y[:self.Nca] = self.y_rest
        y[self.sl12f] = y[self.sl12b] = self.m12.steady_state(0.0)
        self.MLC_rest = self._mlc_inf(self.cp.Ca_rest)
        y[self.ix["I"]] = 0.0
        y[self.ix["MLC"]] = self.MLC_rest
        self.y_rest = y

    # ------------------------------------------------------------- helpers
    def _mlc_inf(self, Ca):
        m = self.mp
        return Ca**m.n_mlck / (Ca**m.n_mlck + m.K_mlck**m.n_mlck)

    def _fca(self, Ca):
        m = self.mp
        return m.f0_ca + (1 - m.f0_ca) * Ca**m.n_ca_pi3k / (Ca**m.n_ca_pi3k + m.K_ca_pi3k**m.n_ca_pi3k)

    # ------------------------------------------------------------- RHS
    def rhs_mig(self, t, y, seg):
        m, c, X = self.mp, self.cp, self.ix
        ATP, ADP = max(y[X["ATP"]], 0.0), max(y[X["ADP"]], 0.0)
        g = seg["grad"]
        dy = np.zeros_like(y)
        # Ca model (P2X4, P2X7, Gq-P2Y all see mean ATP, in M)
        dy[:self.Nca] = MicrogliaCa.rhs(self, t, y[:self.Nca], ATP * 1e-6)
        # Gbg -> PLCbeta adds to IP3 production
        Ca = max(y[self.iCa], 1e-6)
        Gi_f, Gi_b = y[X["Gi_f"]], y[X["Gi_b"]]
        Gi_m = 0.5 * (Gi_f + Gi_b)
        dy[self.iIP3] += c.v_plc * m.w_gi_plc * Gi_m * Ca / (Ca + c.K_plc_ca)
        # nucleotides
        if seg["clamp"]:
            dy[X["ATP"]] = dy[X["ADP"]] = 0.0
        else:
            J1 = m.V_atpase * ATP / (m.Km_atp + ATP)
            J2 = m.V_adpase * ADP / (m.Km_adp + ADP)
            dy[X["ATP"]] = -J1
            dy[X["ADP"]] = J1 - J2
        # P2Y12 front/back
        Ag = (ADP + m.atp_rel * ATP) * 1e-6
        Af, Ab = Ag * (1 + g / 2), Ag * max(1 - g / 2, 0.0)
        Pf, Pb = y[self.sl12f], y[self.sl12b]
        dy[self.sl12f] = Pf @ self.m12.Q(Af)
        dy[self.sl12b] = Pb @ self.m12.Q(Ab)
        RAf, RAb = Pf[self.i_RA] * m.w_p2y12, Pb[self.i_RA] * m.w_p2y12
        dy[X["Gi_f"]] = m.kGi * RAf * (1 - Gi_f) - m.kGioff * Gi_f
        dy[X["Gi_b"]] = m.kGi * RAb * (1 - Gi_b) - m.kGioff * Gi_b
        # LEGI
        I = y[X["I"]]
        dy[X["I"]] = (Gi_m - I) / m.tau_I
        act = m.k_pi3k * self._fca(Ca) * (1 - m.pi3k_block)
        ef, eb = pole_excitation(Pf, Pb, Gi_f, Gi_b, m)
        for side, Gi in (("PIP3_f", ef), ("PIP3_b", eb)):
            P = y[X[side]]
            dy[X[side]] = act * Gi * (1 - P) - m.k_pten * (I + m.i0) * P
        PIP3_m = 0.5 * (y[X["PIP3_f"]] + y[X["PIP3_b"]])
        Akt = y[X["Akt"]]
        dy[X["Akt"]] = m.k_akt * PIP3_m * (1 - Akt) - m.k_akt_off * Akt
        dy[X["MLC"]] = (self._mlc_inf(Ca) - y[X["MLC"]]) / m.tau_mlc
        return dy

    # ------------------------------------------------------------- simulate
    def simulate_mig(self, protocol, y0=None, max_step=2.0, pre_equilibrate=0.0):
        """protocol: list of dicts with keys
             dur (s), ATP (uM or None = keep), ADP (uM or None = keep),
             clamp (bool, default True: perfusion/pipette), grad (default 0).
        Returns t, Y, readouts dict."""
        y = self.y_rest.copy() if y0 is None else np.array(y0, float)
        if pre_equilibrate > 0:
            seg0 = dict(clamp=True, grad=0.0)
            sol = solve_ivp(self.rhs_mig, (0, pre_equilibrate), y, args=(seg0,), method="BDF",
                            rtol=1e-6, atol=1e-9)
            if not sol.success:
                raise RuntimeError(f"Migration pre-equilibration failed: {sol.message}")
            y = sol.y[:, -1]
        ts, Ys, t0 = [], [], 0.0
        for s in protocol:
            seg = dict(clamp=True, grad=0.0, ATP=None, ADP=None, max_step=max_step)
            seg.update(s)
            if seg["ATP"] is not None:
                y[self.ix["ATP"]] = seg["ATP"]
            if seg["ADP"] is not None:
                y[self.ix["ADP"]] = seg["ADP"]
            sol = solve_ivp(self.rhs_mig, (t0, t0 + seg["dur"]), y, args=(seg,), method="BDF",
                            rtol=1e-5, atol=1e-8, max_step=seg["max_step"])
            if not sol.success:
                raise RuntimeError(f"Migration integration failed: {sol.message}")
            ts.append(sol.t if not ts else sol.t[1:])
            Ys.append(sol.y.T if not Ys else sol.y.T[1:])
            y, t0 = sol.y[:, -1].copy(), t0 + seg["dur"]
        t, Y = np.concatenate(ts), np.vstack(Ys)
        return t, Y, self.readouts(t, Y)

    def readouts(self, t, Y):
        m, X = self.mp, self.ix
        f, b = Y[:, X["PIP3_f"]], Y[:, X["PIP3_b"]]
        pol = (f - b) / (f + b + 2 * m.p_noise)
        Akt = Y[:, X["Akt"]]
        motor = m.m0_motor + (1 - m.m0_motor) * Y[:, X["MLC"]] / self.MLC_rest
        speed = (m.v_basal + m.v_max * Akt) * motor
        CI = np.tanh(m.kappa * pol)
        pp = np.clip(pol, 0, None)
        v_proc = m.v_proc_max * pp / (pp + m.K_pol)
        tmin = t / 60.0
        disp = np.concatenate([[0], np.cumsum(np.diff(tmin) * 0.5 * ((speed * CI)[1:] + (speed * CI)[:-1]))])
        path = np.concatenate([[0], np.cumsum(np.diff(tmin) * 0.5 * (speed[1:] + speed[:-1]))])
        return dict(Ca=Y[:, self.iCa], IP3=Y[:, self.iIP3], ATP=Y[:, X["ATP"]], ADP=Y[:, X["ADP"]],
                    Gi=0.5 * (Y[:, X["Gi_f"]] + Y[:, X["Gi_b"]]), PIP3=0.5 * (f + b),
                    Akt=Akt, MLC=Y[:, X["MLC"]], polarity=pol, speed=speed, CI=CI,
                    v_proc=v_proc, displacement=disp, path=path)

    # ------------------------------------------------------------- process extension
    def process_extension(self, C_pip, r0=40.0, a=1.0, lam=200.0, L_tip=5.0, T=1800.0,
                          dt=5.0, r_stop=2.0, bath_ATP=0.0, f_adp=0.3, uniform_bath=True):
        """Process tip moving toward an ATP pipette (or lesion) of radius a (um).
        Steady-state point source with hydrolysis length lam:
            C(r) = C_pip * (a/r) * exp(-(r-a)/lam)
        ADP (from CD39 in the tissue) is taken as f_adp * C(r)          GUESS.
        Source relative gradient across the tip: g = L_tip * (1/r + 1/lam).
        A uniform ATP bath increases mean agonist but adds no gradient.
        Set uniform_bath=False only to replay the v0.4.1 bath control.
        Over each step, hold the concentrations at the starting position
        fixed, then move the tip at the resulting end-of-step velocity.
        Returns t (s), r (um), v (um/min), Ca (uM) at rest and each step end."""
        if not (np.isfinite(dt) and dt > 0 and np.isfinite(T) and T >= 0):
            raise ValueError("Expected finite dt > 0 and T >= 0")
        y = self.y_rest.copy()
        t, r = 0.0, r0
        out = [(t, r, 0.0, y[self.iCa])]
        while t < T and r > r_stop:
            t_end = min(len(out) * dt, T)
            h = t_end - t
            source = C_pip * (a / r) * np.exp(-(r - a) / lam)
            g = min(L_tip * (1 / r + 1 / lam), 1.5)
            if uniform_bath and bath_ATP:
                agonist = (f_adp + self.mp.atp_rel) * source
                total = agonist + self.mp.atp_rel * bath_ATP
                g *= agonist / total if total else 0.
            seg = dict(dur=h, ATP=source + bath_ATP, ADP=f_adp * source, clamp=True, grad=g)
            _, Y, ro = self.simulate_mig([seg], y0=y, max_step=h)
            y = Y[-1]
            v = ro["v_proc"][-1]
            r = max(r - v * h / 60.0, r_stop)
            t = t_end
            out.append((t, r, v, y[self.iCa]))
        return np.array(out).T


def load_default(mp: MigParams = MigParams(), **ca_kw):
    """Build the migration model from the pinned P2X fit and Ca-module fit."""
    m4, m7 = load_calibrated(os.path.join(HERE, "vendor", "fitted_params.json"))
    with open(os.path.join(HERE, "vendor", "ca_params.json"), encoding="utf-8") as stream:
        cp = CaParams(**json.load(stream)["params"])
    cp = dataclasses.replace(cp, **ca_kw)
    return MicrogliaMigration(m4, m7, cp=cp, mp=mp)

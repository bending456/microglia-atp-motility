"""
Microglia with processes, phenotype states and a TNF arm (v0.4, 2026-12-18).

v0.4 closes Ben's loop: Ca2+/P2X7 -> phenotype -> receptor density AND localization
-> TNF release -> (paracrine) back onto activation and purinergic receptors.
    * TNF is a fourth diffusing field (nM). Transcription needs P2X7 drive (and is
      reduced, not abolished, without Ca2+); pro-TNF accumulates and is shed by a
      P2X7-gated TACE step, so release starts ~1 h and keeps rising for hours
      (Hide 2000: 1 mM ATP or 100 uM BzATP; mRNA up by 1 h, release peaks ~6 h,
      325-710 pg/10^6 cells; Suzuki 2004: TAPI blocks shedding).
    * TNFR1 occupancy feeds the activation integrator, pushes P2X4 to the surface
      and lowers P2Y12, so activation spreads to cells that never see the ATP.
    * P2X4 is handled as surface trafficking, not synthesis (Toulme et al.
      2010: total P2X4 protein unchanged, ~3.5x more surface receptor in 3-4 h).
    * P2Y12 LOCALIZATION: each phenotype puts a different share of its P2Y12 on
      the processes, so a rounding cell loses gradient-reading power before it
      loses the receptor.
Set MorphParams.tnf_on = False for the v0.3 behaviour.

Builds on tissue2d.py (Ben's 2D tissue: ATP source wall at x = 0, absorbing
walls elsewhere, crowded and uneven medium). Each microglia is no longer a dot:

    soma (point, radius R_soma) + K processes (arms), each with a length l_k and angle phi_k.
    Tip k sits at  soma + l_k (cos phi_k, sin phi_k).

WHERE EACH PART OF THE CASCADE RUNS
-----------------------------------
Per compartment (the soma and every process tip; local and fast):
    P2Y12 (4-state Markov, local ADP + weak ATP)  -> Gi_c
    A2A occupancy (local adenosine)               -> Gs -> cAMP_c   (Gi_c inhibits adenylyl cyclase)
    PI3K -> PIP3_c, local excitation / global inhibition (LEGI): PIP3_c reports
    whether this compartment sees more P2Y12 drive than the cell as a whole.
Whole cell (soma; slower):
    P2X4, P2X7, Gq-P2Y -> Ca2+/IP3/ER/SOCE (one compartment, driven by the
    membrane-weighted mean ATP over soma and processes; an approximation),
    global PI3K inhibitor I (PTEN-like, tau 60 s), Akt (speed), MLC (contractility),
    activation integrator z (Ca2+ rise + P2X7 opening, tau 10 min) that sets the
    phenotype transition rates, and receptor expression levels.

Literature basis (all numbers below that are not cited are GUESS):
  * P2Y12 sits on the processes; it drives directed process outgrowth toward ATP/ADP
    (Haynes 2006), not baseline surveillance, which needs tonic THIK-1 K+ current
    (Madry 2018). So: surveillance = random length fluctuation, independent of P2Y12;
    directed outgrowth = P2Y12/Gi/PIP3 at the tip.
  * Large processes extend with P2Y12/Gi and collapse when cAMP rises (Bernier 2019).
  * Ca2+ signals are mostly in processes, and extending processes are usually Ca2+-active
    (Umpierre 2020), but process velocity does not need bath Ca2+ (Eyo 2015). Here Ca2+
    is whole-cell and drives activation, not tip speed.
  * Ramified -> amoeboid in slices over several hours: branches withdraw at 0.5-1.5 um/min,
    new protrusions move up to 4 um/min, then cells translocate up to 118 um/h (Stence 2001).
  * P2Y12 falls as cells lose processes (Haynes 2006); activated cells upregulate A2A, and
    ATP (via adenosine, Gs/cAMP/PKA) then makes processes retract and cells move AWAY from
    an ATP source. Reversal needs >12 h of activation (Orr 2009).

PHENOTYPES (per cell, a stochastic state machine; every transition is logged)
------------------------------------------------------------------------------
    S  surveillant / ramified: 6 long processes (~25 um), soma anchored.
    R  reactive / hypertrophic: shorter processes, soma follows its processes (tether).
    A  amoeboid: ball-like, short protrusions (~5 um), soma migrates (v0.1 speed law).
    S -> R -> A when the activation integrator z is high; A -> R -> S when it is low.
    Receptor expression (P2Y12, A2A, P2X4) relaxes toward each phenotype's targets with
    tau_expr (default 12 h, so acute runs barely switch expression).

MOTION
Default behavior is preserved. projected_params() enables the v0.7
local projection rule described in projected_step and results/mechanics.
The following equations describe the legacy preset.
------
Process k:  dl/dt = v_ext * a/(a+K_a) - v_ret * r/(r+K_r) + (l0 - l)/tau_l + surveillance noise
            a = PIP3_k (P2Y12 drive), r = cAMP_k / cAMP_rest - 1 (A2A drive)
            the tip turns up the P2Y12-agonist gradient (weight a) and away from the
            adenosine gradient (weight r); tips of one cell weakly repel each other in angle;
            total process length is capped; tips cannot enter obstacles.
Soma:       polarity vector from the tips, (2/K) sum_k [(PIP3_k - mean)/(2(mean + p_noise))] u_k
            minus w_rep times the same for cAMP (repulsion); CI = tanh(kappa |pol|).
            v = m(ph) * speed * (CI * dir + sqrt(1 - CI^2) * e(theta)) + k_teth(ph) * (tip centroid - soma)
            With K = 2 opposite tips this polarity reduces exactly to the v0.1 front/back formula.

FIELD: ATP, ADP, AMP and adenosine. CD39 (ATP -> ADP -> AMP, tissue + cell-bound at every
compartment), CD73 (AMP -> adenosine), adenosine removal (ADA + uptake).
"""
from __future__ import annotations

import os, sys, dataclasses
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tissue2d import TissueParams, TissueField                 # noqa: E402
from group_model import load_default, MigParams, BatchedCells  # noqa: E402
from migration_model import compartment_excitation             # noqa: E402

PHEN = ("S", "R", "A")


@dataclass
class MorphoTissueParams(TissueParams):
    V73: float = 4.5            # uM/s CD73, Km 15 -> k = 0.3 /s                      GUESS
    Km73: float = 15.0
    k_ado: float = 1.0          # 1/s adenosine removal (ADA, ENT uptake; t1/2 ~0.7 s)   GUESS
    D_ado_free: float = 790.0   # um^2/s adenosine in water
    D_tnf_free: float = 90.0    # um^2/s soluble TNF trimer (~52 kDa)                    GUESS
    k_tnf: float = 1e-3         # 1/s TNF removal (receptor uptake, proteolysis; ~17 min) GUESS


@dataclass
class MorphParams:
    K: int = 6                          # processes per cell (ramified: ~4-7 primary)
    R_soma: float = 5.0                 # um
    w_soma_atp: float = 0.4             # share of ATP-sensing membrane on the soma     GUESS
    # morphology per phenotype (S, R, A)
    ell0: tuple = (25.0, 12.0, 5.0)     # um resting process length                    GUESS
    ell_sd: tuple = (3.0, 3.0, 1.5)     # um surveillance fluctuation (stationary SD)  GUESS
    ell_max: tuple = (60.0, 40.0, 12.0)
    ell_min: float = 2.0
    Ltot_fac: float = 1.6               # total length cap = K * ell0 * Ltot_fac        GUESS
    tau_ell: float = 600.0              # s, relaxation of length to ell0               GUESS
    v_ext_max: float = 3.0              # um/min directed outgrowth (v0.1 v_proc_max)   GUESS
    K_a: float = 0.05                   # PIP3 for half-max outgrowth                   GUESS
    v_ret_max: float = 1.5              # um/min cAMP-driven retraction (Stence 0.5-1.5)
    K_r: float = 1.0                    # fold cAMP rise for half-max retraction        GUESS
    kappa_phi: float = 1.0              # 1/min tip steering                            GUESS
    kappa_sep: float = 0.3              # 1/min angular self-avoidance of a cell's tips GUESS
    sig_phi: float = 0.25               # rad/sqrt(min) angular noise                   GUESS
    fixed_processes: bool = False       # True = "dot" cell: arms frozen at ell0, no steering
    # soma motility per phenotype
    m_soma: tuple = (0.0, 0.25, 1.0)    # share of the v0.1 speed law                   GUESS
    k_teth: tuple = (0.0, 0.05, 0.0)    # 1/min pull toward the tip centroid            GUESS
    anchor_tips: tuple = (True, True, False)  # tips stay put when the soma moves (S, R)
    tau_p: float = 300.0                # s heading persistence of the random part
    w_rep: float = 1.0                  # weight of cAMP (A2A) repulsion in soma polarity GUESS
    c_noise: float = 0.05
    # expression targets per phenotype (relative to surveillant level)
    e12: tuple = (1.0, 0.7, 0.3)        # P2Y12 (Haynes 2006: lost with processes)      GUESS values
    eA: tuple = (0.05, 0.3, 1.0)        # A2A (Orr 2009: up in activated cells)         GUESS values
    e4: tuple = (1.0, 1.3, 1.6)         # P2X4 transcript (Toulme 2010: mRNA 2.4x)    GUESS values
    tau_expr: float = 12 * 3600.0       # s (Orr 2009: reversal needs >12 h)
    # P2Y12 LOCALIZATION: share of the receptor on the processes, per phenotype.
    # A uniform surface density would put 1 - w_soma_atp (0.6) on the processes, so
    # 0.85 means a ramified cell concentrates P2Y12 on its arms and 0.6 means a
    # rounded cell has nowhere to concentrate it (Haynes 2006: P2Y12 on processes).
    loc12: tuple = (0.85, 0.72, 0.60)   #                                               GUESS
    # P2X4 SURFACE TRAFFICKING (Toulme et al. 2010: total protein unchanged,
    # ~3.5x more surface P2X4 within 3-4 h of activation, from lysosomal secretion)
    f4_max: float = 3.0                 # max surface fold-increase                     GUESS
    tau_traf: float = 3 * 3600.0        # s
    w_act_s4: float = 1.0               # weight of the activation drive z              GUESS
    w_tnf_s4: float = 1.0               # weight of TNFR1 occupancy                     GUESS
    K_z_s4: float = 0.3                 #                                               GUESS
    # TNF (Hide 2000, Suzuki 2004: P2X7 -> ERK/JNK -> TNF mRNA at ~1 h, p38 and TACE
    # shedding, release peaks ~6 h; 1 mM ATP or 100 uM BzATP needed; Ca2+-free reduces
    # but does not abolish release)
    K_O7: float = 0.02                  # P2X7 open fraction for half-max transcription GUESS
    f_ca_txn: float = 0.4               # Ca-independent share of TNF transcription     GUESS
    tau_txn: float = 1800.0             # s, mRNA rise (Hide: mRNA up within ~1 h)
    k_tr: float = 1 / 3600.0            # 1/s pro-TNF synthesis per unit mRNA           GUESS
    k_deg_pro: float = 1 / 7200.0       # 1/s pro-TNF turnover                          GUESS
    k_shed: float = 1 / 1800.0          # 1/s TACE shedding at full P2X7 drive          GUESS
    Q_tnf: float = 2.0e4                # nM um^2 per unit shed (sets local TNF scale)  GUESS
    K_tnf: float = 0.1                  # nM, TNFR1 occupancy half-max                  GUESS
    w_tnf_z: float = 0.5                # TNFR1 -> activation drive (paracrine priming) GUESS
    w_tnf_12: float = 0.5               # TNFR1 -> P2Y12 expression target (down)       GUESS
    tnf_on: bool = True                 # False = TNF arm off (v0.3 behaviour)
    # A2A -> Gs -> cAMP, with Gi inhibition of adenylyl cyclase
    K_A2A: float = 0.3                  # uM adenosine                                   GUESS
    k_ac: float = 0.1                   # 1/s                                            GUESS
    b0: float = 0.1                     # basal cyclase activity (sets cAMP_rest)
    alpha_i: float = 0.8                # max Gi inhibition of cyclase                   GUESS
    k_pde: float = 0.1                  # 1/s                                            GUESS
    # activation integrator and phenotype transitions
    tau_z: float = 600.0                # s                                              GUESS
    K_zca: float = 0.05                 # uM Ca2+ above rest for half drive              GUESS
    w7: float = 5.0                     # weight of P2X7 open fraction                   GUESS
    k_SR: float = 1 / 1200.0            # 1/s at full drive                              GUESS
    K_SR: float = 0.2
    k_RA: float = 1 / 3600.0            # 1/s                                            GUESS
    K_RA: float = 0.5
    k_RS: float = 1 / 7200.0            # 1/s at zero drive                              GUESS
    k_AR: float = 1 / 14400.0           # 1/s                                            GUESS
    n_hill: float = 2.0
    allow_transitions: bool = True
    init_phen: int = 0                  # 0 S, 1 R, 2 A
    init_expr: tuple | None = None      # (e12, eA, e4) at t = 0; None = targets of init_phen
    mechanics: str = "legacy"           # opt-in signed tip velocity or v0.6 rules
    cue_half: float = 0.05              # relative spatial contrast, model assumption

    def __post_init__(self):
        if self.mechanics not in ("legacy", "projected"):
            raise ValueError("Unknown process mechanics")
        if not np.isfinite(self.cue_half) or self.cue_half <= 0:
            raise ValueError("cue_half must be finite and positive")


def projected_params(**overrides):
    """Projected tip motion with the 24 h LPS expression proxy.

    Pair with migration_model.tip_speed_params(). The transcript changes
    set relative functional targets under an explicit proportionality
    assumption. The historical defaults and presets are unchanged.
    """
    return dataclasses.replace(MorphParams(
        mechanics="projected", v_ext_max=6., K_a=.1,
        e12=(1., .7, .19), eA=(.05, .3, .05*54.90)), **overrides)


def allocate_length(ell, dl, l0, lmax, mo):
    """Spend available length on new growth without shrinking settled arms.

    A transition into a smaller phenotype can itself leave a cell over
    budget. Only then shorten retained shafts above the minimum as well.
    """
    budget = ell.shape[1] * l0 * mo.Ltot_fac
    floor = mo.ell_min
    if np.any(budget < ell.shape[1] * floor):
        raise ValueError("Length budget is below the sum of minimum lengths")
    proposed = np.clip(ell + dl, floor, lmax)
    retained = np.minimum(ell, proposed)
    growth = proposed - retained
    available = budget - retained.sum(axis=1, keepdims=True)
    if np.any(available < 0):
        excess = np.maximum(retained - floor, 0.)
        factor = (budget - ell.shape[1]*floor) / np.maximum(excess.sum(axis=1, keepdims=True), 1e-12)
        retained = floor + excess * np.minimum(factor, 1.)
    fraction = np.clip(available / np.maximum(growth.sum(axis=1, keepdims=True), 1e-12), 0., 1.)
    return retained + fraction * growth


def projected_step(ell, phi, sa, sr, smp, l0, sd, lmax, mo, mp, dt, noise_l, noise_phi):
    """Advance shafts using local fields only. Lengths in µm, dt in seconds.

    sa and sr are PIP3 and excess-cAMP responses in [0, 1]. The gradient
    projection selects extension versus withdrawal. Tangential velocity is
    converted to angular velocity at the current arm length. Neither the
    target position nor a scoring radius is available to this rule.
    """
    minute = dt / 60.
    gx, gy = smp["gx"][:, 1:], smp["gy"][:, 1:]
    nx, ny = smp["nx"][:, 1:], smp["ny"][:, 1:]
    g = np.hypot(gx, gy)
    n = np.hypot(nx, ny)
    ag = smp["B"] + mp.atp_rel * smp["A"]
    soma, tip = ag[:, :1], ag[:, 1:]
    kd = mp.koff / mp.kon * 1e6
    floor = mo.cue_half * (kd + soma + tip)
    scaled = (l0 * g)**2
    # A tip on a local plateau can differ from its soma even at zero
    # slope. In a uniform bath both contrasts vanish and growth is radial.
    bias = scaled / (scaled + floor**2)
    spatial = scaled + (tip - soma)**2
    engaged = spatial / (spatial + floor**2)
    c, s = np.cos(phi), np.sin(phi)
    parallel = (gx*c + gy*s) / np.maximum(g, 1e-12)
    transverse = (gy*c - gx*s) / np.maximum(g, 1e-12)
    away = (ny*c - nx*s) / np.maximum(n, 1e-12)
    axial = mo.v_ext_max*np.maximum(parallel, 0.) + mo.v_ret_max*np.minimum(parallel, 0.)
    # The fraction recruited for cAMP-dependent withdrawal cannot also
    # drive extension. The two motor fractions sum to at most one.
    protrude = sa * (1.-sr)
    motor = protrude * (mo.v_ext_max*(1.-engaged) + bias*axial) - mo.v_ret_max*sr
    free = 1. - protrude*engaged
    fluctuation = sd * np.sqrt(2.*dt/mo.tau_ell)
    dl = motor*minute + free*(l0-ell)*(dt/mo.tau_ell) + fluctuation*noise_l
    new_length = allocate_length(ell, dl, l0, lmax, mo)
    turn = np.minimum(mo.kappa_phi, mo.v_ext_max/ell)
    # Outward-facing shafts preferentially withdraw before turning.
    steer = turn * protrude * bias * transverse * np.minimum(1., 1.+parallel)**2
    steer -= np.minimum(mo.kappa_phi, mo.v_ret_max/ell) * sr * away
    sep = np.sin(phi[:, :, None] - phi[:, None, :]).mean(axis=2)
    steer += free * np.minimum(mo.kappa_sep, mo.v_ext_max/ell) * sep
    # Bound lateral diffusion by the same physical scale as axial noise.
    jitter = np.minimum(mo.sig_phi*np.sqrt(minute), fluctuation/ell)
    return new_length, phi + minute*steer + jitter*noise_phi


def hill(x, K, n):
    x = np.clip(x, 0, None)
    return x ** n / (x ** n + K ** n)


# ============================================================================
# Field with adenosine
# ============================================================================
class MorphoField(TissueField):
    def __init__(self, tp: MorphoTissueParams):
        super().__init__(tp)
        L = self._laplacian(self.D * tp.D_ado_free / tp.D_free)
        self.solveN = self._factor(L, self.sink.ravel())
        LT = self._laplacian(self.D * tp.D_tnf_free / tp.D_free)
        self.solveT = self._factor(LT, self.sink.ravel())
        self.M = np.zeros_like(self.A)   # AMP
        self.N = np.zeros_like(self.A)   # adenosine
        self.T = np.zeros_like(self.A)   # soluble TNF (nM)

    def step(self, t, dt, comp_pos, k_comp, soma_pos, Q, Q_tnf=None):
        tp = self.tp
        kcell = self.deposit(comp_pos, k_comp)
        rel = self.deposit(soma_pos, Q) if np.any(Q > 0) else 0.0
        relT = self.deposit(soma_pos, Q_tnf) if (Q_tnf is not None and np.any(Q_tnf > 0)) else 0.0
        h = tp.dt_field
        for k in range(max(1, int(round(dt / h)))):
            on = (t + k * h) < tp.t_src_off
            A, B, M, N = self.A, self.B, self.M, self.N
            Tn = np.clip(self.T + h * (relT - tp.k_tnf * self.T), 0, None)
            Tn[self.sink] = 0.0
            self.T = np.clip(self.solveT(Tn.ravel()).reshape(Tn.shape), 0, None)
            J1 = tp.Vbg_atp * A / (tp.Km_atp + A) + kcell * A
            J2 = tp.Vbg_adp * B / (tp.Km_adp + B) + kcell * B
            J3 = tp.V73 * M / (tp.Km73 + M)
            J4 = tp.k_ado * N
            A = np.clip(A + h * (rel - J1), 0, None)
            B = np.clip(B + h * (J1 - J2), 0, None)
            M = np.clip(M + h * (J2 - J3), 0, None)
            N = np.clip(N + h * (J3 - J4), 0, None)
            A[self.src] = tp.A_src if on else 0.0
            for F in (A, B, M, N):
                F[self.sink] = 0.0
            self.A = np.clip(self.solveA(A.ravel()).reshape(A.shape), 0, None)
            self.B = np.clip(self.solveB(B.ravel()).reshape(B.shape), 0, None)
            self.M = np.clip(self.solveB(M.ravel()).reshape(M.shape), 0, None)
            self.N = np.clip(self.solveN(N.ravel()).reshape(N.shape), 0, None)

    def sample_all(self, pts, w_atp):
        h = self.tp.dx
        G = self.B + w_atp * self.A
        gx, gy = np.gradient(G, h, h)
        nx_, ny_ = np.gradient(self.N, h, h)
        I, J, W = self.weights(pts)
        f = lambda F: (F[I, J] * W).sum(1)
        return dict(A=f(self.A), B=f(self.B), N=f(self.N), T=f(self.T),
                    gx=f(gx), gy=f(gy), nx=f(nx_), ny=f(ny_))


# ============================================================================
# Batched signalling with compartments
# ============================================================================
class MorphoCells(BatchedCells):
    NV = 7  # per compartment: R, RA, RAd, Rd (P2Y12), Gi, PIP3, cAMP

    def __init__(self, cell, mo: MorphParams):
        super().__init__(cell)          # Ca-part weights (w4, w7) and Markov blocks
        self.mo = mo
        self.C = mo.K + 1
        self.Nca = cell.Nca
        self.o = self.Nca
        self.iI = self.o + self.NV * self.C
        self.iAkt, self.iMLC, self.iZ = self.iI + 1, self.iI + 2, self.iI + 3
        self.iMrna, self.iPro, self.iS4 = self.iI + 4, self.iI + 5, self.iI + 6
        self.Ns = self.iI + 7
        self.c_rest = mo.b0 * mo.k_ac / mo.k_pde
        y = np.zeros(self.Ns)
        y[:self.Nca] = cell.y_rest[:self.Nca]
        comp = np.zeros((self.C, self.NV))
        comp[:, :4] = cell.m12.steady_state(0.0)
        comp[:, 6] = self.c_rest
        y[self.o:self.iI] = comp.ravel()
        y[self.iMLC] = cell.MLC_rest
        y[self.iS4] = 1.0
        self.y_rest = y
        self.g7 = cell.m7.g_rel / cell.m7.g_rel.max()

    def shed_rate(self, Y):
        """TACE shedding of pro-TNF (per cell), gated by the P2X7 open fraction."""
        mo = self.mo
        O7 = Y[:, self.c.sl7] @ self.g7
        return mo.k_shed * (O7 / (O7 + mo.K_O7)) * np.clip(Y[:, self.iPro], 0, None)

    def loc_weights(self, phen):
        """Per-compartment P2Y12 density multiplier (soma first, then the K tips).
        Receptor is conserved: a uniform density gives 1 everywhere."""
        mo = self.mo
        f_tip = np.array(mo.loc12)[phen]
        w_s = mo.w_soma_atp
        out = np.empty((len(phen), self.C))
        out[:, 0] = (1 - f_tip) / w_s
        out[:, 1:] = (f_tip / (1 - w_s))[:, None]
        return out

    def comp(self, Y):
        return Y[:, self.o:self.iI].reshape(len(Y), self.C, self.NV)

    def rhs(self, t, yflat, ATP_eff, ATPc, ADPc, Adoc, e12, eA, e4, tnfr=None, loc=None):
        c, cp, mp, mo = self.c, self.c.cp, self.c.mp, self.mo
        n = len(ATP_eff)
        Y = yflat.reshape(n, self.Ns)
        dY = np.zeros_like(Y)
        if tnfr is None:
            tnfr = np.zeros(n)
        if loc is None:
            loc = np.ones((n, self.C))
        # ---- whole-cell Ca2+ model (P2X4, P2X7, Gq-P2Y see the membrane-weighted ATP)
        A_M = (ATP_eff * 1e-6)[:, None]
        for sl, Q0, Q1 in self.Q:
            P = Y[:, sl]
            dY[:, sl] = P @ Q0 + A_M * (P @ Q1)
        G, IP3, Ca, CaER, h, s = (Y[:, k] for k in (c.iG, c.iIP3, c.iCa, c.iER, c.ih, c.iS))
        Ca = np.maximum(Ca, 1e-6)
        RAy = Y[:, c.sly][:, c.my.idx["RA"]] * cp.w_p2y
        dY[:, c.iG] = cp.kG * RAy * (1 - G) - cp.kGoff * G
        X = self.comp(Y)
        dX = np.zeros_like(X)
        Gi = X[..., 4]
        Gi_m = Gi.mean(1)
        fplc = Ca / (Ca + cp.K_plc_ca)
        dY[:, c.iIP3] = cp.v_plc * (G + mp.w_gi_plc * Gi_m) * fplc - cp.k_ip3 * (IP3 - cp.IP3_rest)
        m_ = IP3 / (IP3 + cp.d1); n_ = Ca / (Ca + cp.d5)
        Jrel = cp.v_ip3r * (m_ * n_ * h) ** 3 * (CaER - Ca)
        Jleak = cp.v_erleak * (CaER - Ca)
        Jserca = (1 - cp.serca_block) * cp.v_serca * Ca ** 2 / (cp.K_serca ** 2 + Ca ** 2)
        J4 = (Y[:, c.sl4] @ self.w4) * e4 * Y[:, self.iS4]
        J7 = Y[:, c.sl7] @ self.w7
        Jsoce = cp.ext_ca * cp.v_soce * s
        Jpmca = cp.v_pmca * Ca ** 2 / (cp.K_pmca ** 2 + Ca ** 2)
        dY[:, c.iCa] = Jrel + Jleak - Jserca + J4 + J7 + Jsoce + c.J_pmleak * (cp.ext_ca > 0) - Jpmca
        dY[:, c.iER] = cp.beta_er * (Jserca - Jrel - Jleak) / cp.c1
        dY[:, c.ih] = cp.a2 * (cp.d2 * (IP3 + cp.d1) / (IP3 + cp.d3) * (1 - h) - Ca * h)
        dY[:, c.iS] = (cp.K_soce ** cp.n_soce / (cp.K_soce ** cp.n_soce + CaER ** cp.n_soce) - s) / cp.tau_soce
        # ---- per compartment: P2Y12 -> Gi, A2A -> cAMP, PIP3 (LEGI)
        Ag = (ADPc + mp.atp_rel * ATPc) * 1e-6
        P = X[..., :4]
        Q0, Q1 = self.Q12
        dX[..., :4] = P @ Q0 + Ag[..., None] * (P @ Q1)
        RA = P[..., self.c.i_RA] * mp.w_p2y12 * e12[:, None] * loc
        dX[..., 4] = mp.kGi * RA * (1 - Gi) - mp.kGioff * Gi
        I = Y[:, self.iI]
        dY[:, self.iI] = (Gi_m - I) / mp.tau_I
        fca = mp.f0_ca + (1 - mp.f0_ca) * Ca ** mp.n_ca_pi3k / (Ca ** mp.n_ca_pi3k + mp.K_ca_pi3k ** mp.n_ca_pi3k)
        act = mp.k_pi3k * fca * (1 - mp.pi3k_block)
        PIP3 = X[..., 5]
        excitation = compartment_excitation(P, Gi, mp, e12[:, None])
        dX[..., 5] = act[:, None] * excitation * (1 - PIP3) - mp.k_pten * (I + mp.i0)[:, None] * PIP3
        theta = Adoc / (Adoc + mo.K_A2A)
        dX[..., 6] = (mo.k_ac * (mo.b0 + eA[:, None] * theta) * np.clip(1 - mo.alpha_i * Gi, 0, None)
                      - mo.k_pde * X[..., 6])
        dY[:, self.o:self.iI] = dX.reshape(n, -1)
        dY[:, self.iAkt] = mp.k_akt * PIP3.mean(1) * (1 - Y[:, self.iAkt]) - mp.k_akt_off * Y[:, self.iAkt]
        mlc_inf = Ca ** mp.n_mlck / (Ca ** mp.n_mlck + mp.K_mlck ** mp.n_mlck)
        dY[:, self.iMLC] = (mlc_inf - Y[:, self.iMLC]) / mp.tau_mlc
        x = np.clip(Ca - cp.Ca_rest, 0, None)
        O7 = Y[:, c.sl7] @ self.g7
        ca_gain = x ** 2 / (x ** 2 + mo.K_zca ** 2)
        u = ca_gain + mo.w7 * O7 + mo.w_tnf_z * tnfr
        dY[:, self.iZ] = (u - Y[:, self.iZ]) / mo.tau_z
        # ---- TNF: P2X7 (+ Ca2+) -> transcription -> pro-TNF -> TACE shedding
        x7 = O7 / (O7 + mo.K_O7)
        txn = x7 * (mo.f_ca_txn + (1 - mo.f_ca_txn) * ca_gain) if mo.tnf_on else 0.0
        dY[:, self.iMrna] = (txn - Y[:, self.iMrna]) / mo.tau_txn
        shed = mo.k_shed * x7 * np.clip(Y[:, self.iPro], 0, None)
        dY[:, self.iPro] = mo.k_tr * Y[:, self.iMrna] - shed - mo.k_deg_pro * Y[:, self.iPro]
        # ---- P2X4 surface trafficking (activation and TNF both drive it)
        drive = np.clip(mo.w_act_s4 * hill(Y[:, self.iZ], mo.K_z_s4, mo.n_hill) + mo.w_tnf_s4 * tnfr, 0, 1)
        dY[:, self.iS4] = (1 + (mo.f4_max - 1) * drive - Y[:, self.iS4]) / mo.tau_traf
        return dY.ravel()

    def jacobian_sparsity(self, n):
        """Possible RHS dependencies, with fields and expression fixed during BDF.

        The diagonal covers self-dependence. Keep this mask synchronized with
        rhs and the competitive excitation rule when adding pathways.
        """
        c = self.c
        mask = np.eye(self.Ns, dtype=bool)
        for sl, q0, q1 in self.Q:
            mask[sl, sl] |= ((q0 != 0) | (q1 != 0)).T
        bases = self.o + self.NV * np.arange(self.C)
        gi, pip = bases + 4, bases + 5
        g4 = c.sl4.start + np.flatnonzero(self.w4)
        g7 = c.sl7.start + np.flatnonzero(self.g7)
        mask[c.iG, c.sly.start + c.my.idx["RA"]] = True
        mask[c.iIP3, [c.iG, c.iCa, *gi]] = True
        mask[c.iCa, [*g4, *g7, c.iIP3, c.iER, c.ih, c.iS, self.iS4]] = True
        mask[c.iER, [c.iIP3, c.iCa, c.ih]] = True
        mask[c.ih, [c.iCa, c.iIP3]] = True
        mask[c.iS, c.iER] = True
        mask[self.iI, gi] = True
        mask[self.iAkt, pip] = True
        mask[self.iMLC, c.iCa] = True
        mask[self.iZ, [c.iCa, *g7]] = True
        mask[self.iMrna, [c.iCa, *g7]] = True
        mask[self.iPro, [self.iMrna, *g7]] = True
        mask[self.iS4, self.iZ] = True
        for base in bases:
            mask[base:base + 4, base:base + 4] = True
            mask[base + 4, base + c.i_RA] = True
            mask[base + 5, [c.iCa, self.iI, base + 4]] = True
            mask[base + 6, base + 4] = True
        if c.mp.sensing == "competitive":
            # Every PIP3 row uses the cell-wide sums over R, RA and Gi.
            mask[np.ix_(pip, np.r_[bases, bases + 1, gi])] = True
        return sp.kron(sp.eye(n, dtype=bool, format="csc"), sp.csc_matrix(mask), format="csc")

    def rhs_vectorized(self, t, y, *args):
        """Stack BDF's finite-difference columns in the cell dimension of rhs."""
        k = y.shape[1]
        if k == 1:
            return self.rhs(t, y[:, 0], *args)[:, None]
        repeated = [None if a is None else np.tile(a, (k,) + (1,) * (a.ndim - 1)) for a in args]
        return self.rhs(t, y.T.ravel(), *repeated).reshape(k, -1).T

    def advance(self, Y, dt, args, jac_sp, *, fast_jacobian=False):
        rhs = self.rhs_vectorized if fast_jacobian else self.rhs
        sol = solve_ivp(rhs, (0, dt), Y.ravel(), args=args, method="BDF",
                        rtol=1e-5, atol=1e-8, jac_sparsity=jac_sp, vectorized=fast_jacobian)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.y[:, -1].reshape(Y.shape)


# ============================================================================
# Simulation
# ============================================================================
def simulate_morpho(n_cells=40, T=7200.0, dt=5.0, tp: MorphoTissueParams = MorphoTissueParams(),
                    mp: MigParams = MigParams(), mo: MorphParams = MorphParams(), seed=0,
                    save_every=30.0, field_every=120.0, verbose=False, *,
                    field=None, initial_soma=None, fast_jacobian=False):
    """Run the tissue model or a controlled assay with a prescribed field.

    A supplied field must implement the MorphoField sampling, snapshot and
    step interface. Supply a fresh instance for each independent run.
    Optional soma coordinates still pass through the normal exclusion rules.
    fast_jacobian groups finite differences using within-cell dependencies
    and evaluates them together. The default keeps the original dense blocks.
    """
    rng = np.random.default_rng(seed)
    cell = load_default(mp)
    mc = MorphoCells(cell, mo)
    fld = MorphoField(tp) if field is None else field
    K, C = mo.K, mo.K + 1
    obst = np.array(fld.obst) if len(fld.obst) else np.zeros((0, 3))
    # --- soma positions: jittered grid (random but even), outside obstacles
    if initial_soma is None:
        nxc = int(round(np.sqrt(n_cells * tp.Lx / tp.Ly))); nyc = int(np.ceil(n_cells / nxc))
        gx_, gy_ = np.meshgrid((np.arange(nxc) + 0.5) / nxc * tp.Lx, (np.arange(nyc) + 0.5) / nyc * tp.Ly, indexing="ij")
        soma = np.stack([gx_.ravel(), gy_.ravel()], 1)[:n_cells].astype(float)
        soma += rng.uniform(-0.35, 0.35, soma.shape) * np.array([tp.Lx / nxc, tp.Ly / nyc])
    else:
        soma = np.array(initial_soma, dtype=float, copy=True)
        if soma.shape != (n_cells, 2) or not np.isfinite(soma).all():
            raise ValueError("Expected one finite pair of soma coordinates per cell")

    def push_soma(p):
        for cx, cy, r in obst:
            d = p - (cx, cy); rr = np.hypot(d[:, 0], d[:, 1]); rmin = r + mo.R_soma
            ins = rr < rmin
            p[ins] = np.array([cx, cy]) + d[ins] / np.maximum(rr[ins], 1e-9)[:, None] * rmin
        p[:, 0] = np.clip(p[:, 0], mo.R_soma, tp.Lx - mo.R_soma)
        p[:, 1] = np.clip(p[:, 1], mo.R_soma, tp.Ly - mo.R_soma)
        # soft soma-soma exclusion
        for _ in range(3):
            d = p[:, None, :] - p[None, :, :]
            r = np.hypot(d[..., 0], d[..., 1]) + np.eye(len(p)) * 1e9
            ov = np.clip(2 * mo.R_soma - r, 0, None)
            if not ov.any():
                break
            p = p + ((d / r[..., None]) * (0.5 * ov)[..., None]).sum(1)
        return p

    soma = push_soma(soma)
    n = len(soma)
    phen = np.full(n, mo.init_phen, int)
    T12, TA, T4 = (np.array(v, float) for v in (mo.e12, mo.eA, mo.e4))
    if mo.init_expr is None:
        e12, eA, e4 = T12[phen].copy(), TA[phen].copy(), T4[phen].copy()
    else:
        e12, eA, e4 = (np.full(n, v, float) for v in mo.init_expr)
    ell0_t, sd_t, lmax_t = (np.array(v, float) for v in (mo.ell0, mo.ell_sd, mo.ell_max))
    ell = np.clip(ell0_t[phen][:, None] + sd_t[phen][:, None] * rng.standard_normal((n, K)), mo.ell_min, None)
    if mo.fixed_processes:
        ell = np.repeat(ell0_t[phen][:, None], K, 1)
    phi = rng.uniform(0, 2 * np.pi, (n, 1)) + 2 * np.pi * np.arange(K)[None, :] / K
    if not mo.fixed_processes:
        phi = phi + 0.3 * rng.standard_normal((n, K))
    theta = rng.uniform(0, 2 * np.pi, n)
    Y = np.tile(mc.y_rest, (n, 1))
    jac = (mc.jacobian_sparsity(n) if fast_jacobian else
           sp.block_diag([np.ones((mc.Ns, mc.Ns))] * n, format="csr"))
    r_act, q = np.zeros(n), np.ones(n)
    Hr = lambda ca: ca ** tp.n_rel / (ca ** tp.n_rel + tp.K_rel ** tp.n_rel)
    H0 = Hr(cell.cp.Ca_rest)
    k_comp = np.full(n * C, tp.k_cd39_cell * tp.a_cell / C)
    events = []
    keys = ("t", "soma", "tips", "phen", "Ca", "z", "CIvec", "vsoma", "e12", "eA", "Ptip", "cAMPfold",
            "ATP_eff", "ADP_soma", "Ado_soma", "Q", "ell", "TNF_soma", "tnfr", "s4", "proTNF", "Qtnf")
    rec = {k: [] for k in keys}
    frec = dict(t=[], A=[], B=[], N=[], T=[])
    vsoma = np.zeros((n, 2))
    nsteps = int(round(T / dt))
    next_save, next_field = 0.0, 0.0

    def tip_pos(soma, ell, phi):
        return soma[:, None, :] + ell[..., None] * np.stack([np.cos(phi), np.sin(phi)], -1)

    for step in range(nsteps + 1):
        t = step * dt
        # ----- geometry and sampling
        tips = tip_pos(soma, ell, phi)
        comp = np.concatenate([soma[:, None, :], tips], 1)            # (n, C, 2)
        smp = {k: v.reshape(n, C) for k, v in fld.sample_all(comp.reshape(-1, 2), mp.atp_rel).items()}
        wl = ell / ell.sum(1, keepdims=True)
        ATP_eff = mo.w_soma_atp * smp["A"][:, 0] + (1 - mo.w_soma_atp) * (wl * smp["A"][:, 1:]).sum(1)
        X = mc.comp(Y)
        PIP3, cAMP = X[..., 5], X[..., 6]
        Ca, z = Y[:, cell.iCa], Y[:, mc.iZ]
        tnf_s = smp["T"][:, 0]
        tnfr = tnf_s / (tnf_s + mo.K_tnf)
        loc = mc.loc_weights(phen)
        Qtnf = mo.Q_tnf * mc.shed_rate(Y)
        # ----- soma polarity from the tips
        u = np.stack([np.cos(phi), np.sin(phi)], -1)
        Pt, Pm = PIP3[:, 1:], PIP3[:, 1:].mean(1, keepdims=True)
        Ct, Cm = cAMP[:, 1:], cAMP[:, 1:].mean(1, keepdims=True)
        polP = (2 / K) * (((Pt - Pm) / (2 * (Pm + mp.p_noise)))[..., None] * u).sum(1)
        polC = (2 / K) * (((Ct - Cm) / (2 * (Cm + mo.c_noise)))[..., None] * u).sum(1)
        pol = polP - mo.w_rep * polC
        mag = np.hypot(pol[:, 0], pol[:, 1])
        CI = np.tanh(mp.kappa * mag)
        dirv = pol / np.maximum(mag, 1e-12)[:, None]
        Q = tp.Q_max * r_act * q
        if t >= next_save - 1e-9:
            for k_, v_ in (("t", t), ("soma", soma), ("tips", tips), ("phen", phen), ("Ca", Ca), ("z", z),
                           ("CIvec", CI[:, None] * dirv), ("vsoma", vsoma * 60), ("e12", e12), ("eA", eA),
                           ("Ptip", Pt.mean(1)), ("cAMPfold", Cm[:, 0] / mc.c_rest), ("ATP_eff", ATP_eff),
                           ("ADP_soma", smp["B"][:, 0]), ("Ado_soma", smp["N"][:, 0]), ("Q", Q), ("ell", ell),
                           ("TNF_soma", tnf_s), ("tnfr", tnfr), ("s4", Y[:, mc.iS4]),
                           ("proTNF", Y[:, mc.iPro]), ("Qtnf", Qtnf)):
                rec[k_].append(np.array(v_, copy=True))
            next_save += save_every
            if verbose:
                cnt = np.bincount(phen, minlength=3)
                print(f"t={t/60:6.1f}  S/R/A={cnt}  x={soma[:,0].mean():5.0f}  len={ell.mean():4.1f}  "
                      f"Ca={1e3*Ca.mean():.0f} nM  z={z.max():.2f}  TNF={fld.T.max():.3f} nM  "
                      f"s4={Y[:, mc.iS4].max():.2f}  events={len(events)}", flush=True)
        if t >= next_field - 1e-9:
            frec["t"].append(t); frec["A"].append(fld.A.astype(np.float32))
            frec["B"].append(fld.B.astype(np.float32)); frec["N"].append(fld.N.astype(np.float32))
            frec["T"].append(fld.T.astype(np.float32))
            next_field += field_every
        if step == nsteps:
            break
        # ----- 1. signalling
        Y = mc.advance(Y, dt, (ATP_eff, smp["A"], smp["B"], smp["N"], e12, eA, e4, tnfr, loc),
                       jac, fast_jacobian=fast_jacobian)
        X = mc.comp(Y)
        PIP3, cAMP = X[..., 5], X[..., 6]
        Ca, z = Y[:, cell.iCa], Y[:, mc.iZ]
        ro = mc.readouts_morpho(Y)
        # ----- 2. expression and phenotype transitions
        f = np.exp(-dt / mo.tau_expr)
        tgt12 = T12[phen] * np.clip(1 - mo.w_tnf_12 * tnfr, 0, 1)   # TNF also lowers P2Y12
        e12 = tgt12 + (e12 - tgt12) * f
        eA = TA[phen] + (eA - TA[phen]) * f
        e4 = T4[phen] + (e4 - T4[phen]) * f
        if mo.allow_transitions:
            kSR = mo.k_SR * hill(z, mo.K_SR, mo.n_hill)
            kRA = mo.k_RA * hill(z, mo.K_RA, mo.n_hill)
            kRS = mo.k_RS * (1 - hill(z, mo.K_SR, mo.n_hill))
            kAR = mo.k_AR * (1 - hill(z, mo.K_RA, mo.n_hill))
            U, V = rng.random(n), rng.random(n)
            new = phen.copy()
            sS, sR, sA = phen == 0, phen == 1, phen == 2
            go = sS & (U < 1 - np.exp(-kSR * dt)); new[go] = 1
            ktot = kRA + kRS
            go = sR & (U < 1 - np.exp(-ktot * dt))
            toA = go & (V < kRA / np.maximum(ktot, 1e-30)); new[toA] = 2; new[go & ~toA] = 0
            go = sA & (U < 1 - np.exp(-kAR * dt)); new[go] = 1
            for i in np.where(new != phen)[0]:
                events.append((t + dt, i, phen[i], new[i]))
            phen = new
        # ----- 3. ATP release (optional relay, from the soma)
        act = np.clip(Hr(Ca) - H0, 0, None) / (1 - H0)
        r_act = act + (r_act - act) * np.exp(-dt / tp.tau_rel)
        Q = tp.Q_max * r_act * q
        q = np.clip(q + dt * ((1 - q) / tp.tau_refill - Q / tp.pool), 0, 1)
        # ----- 4. processes
        Pt = PIP3[:, 1:]
        a = np.clip(Pt, 0, None); sa = a / (a + mo.K_a)
        r = np.clip(cAMP[:, 1:] / mc.c_rest - 1, 0, None); sr = r / (r + mo.K_r)
        l0, sd, lmax = ell0_t[phen][:, None], sd_t[phen][:, None], lmax_t[phen][:, None]
        if not mo.fixed_processes and mo.mechanics == "projected":
            ell, phi = projected_step(ell, phi, sa, sr, smp, l0, sd, lmax, mo, mp, dt,
                                      rng.standard_normal((n, K)), rng.standard_normal((n, K)))
        elif not mo.fixed_processes:
            dl = (dt / 60 * (mo.v_ext_max * sa - mo.v_ret_max * sr) + (l0 - ell) * dt / mo.tau_ell
                  + sd * np.sqrt(2 * dt / mo.tau_ell) * rng.standard_normal((n, K)))
            ell = np.clip(ell + dl, mo.ell_min, lmax)
            Ltot = K * l0[:, 0] * mo.Ltot_fac
            over = ell.sum(1) > Ltot
            ell[over] *= (Ltot[over] / ell[over].sum(1))[:, None]
            gxt, gyt = smp["gx"][:, 1:], smp["gy"][:, 1:]
            nxt, nyt = smp["nx"][:, 1:], smp["ny"][:, 1:]
            psi, psiN = np.arctan2(gyt, gxt), np.arctan2(nyt, nxt)
            hg = np.hypot(gxt, gyt) > 1e-12; hn = np.hypot(nxt, nyt) > 1e-12
            dphi = mo.kappa_phi * (sa * np.sin(psi - phi) * hg - sr * np.sin(psiN - phi) * hn)
            dphi += mo.kappa_sep * np.sin(phi[:, :, None] - phi[:, None, :]).sum(2) / K
            phi = phi + dt / 60 * dphi + mo.sig_phi * np.sqrt(dt / 60) * rng.standard_normal((n, K))
        else:
            ell = np.repeat(l0, K, 1)
        # ----- 5. soma
        u = np.stack([np.cos(phi), np.sin(phi)], -1)
        Pm = Pt.mean(1, keepdims=True)
        Ct = cAMP[:, 1:]; Cm = Ct.mean(1, keepdims=True)
        polP = (2 / K) * (((Pt - Pm) / (2 * (Pm + mp.p_noise)))[..., None] * u).sum(1)
        polC = (2 / K) * (((Ct - Cm) / (2 * (Cm + mo.c_noise)))[..., None] * u).sum(1)
        pol = polP - mo.w_rep * polC
        mag = np.hypot(pol[:, 0], pol[:, 1])
        CI = np.tanh(mp.kappa * mag)
        dirv = pol / np.maximum(mag, 1e-12)[:, None]
        e = np.stack([np.cos(theta), np.sin(theta)], 1)
        m_ = np.array(mo.m_soma)[phen]; kt = np.array(mo.k_teth)[phen]
        tips_old = tip_pos(soma, ell, phi)
        vsoma = (m_ * ro["speed"] / 60)[:, None] * (CI[:, None] * dirv + np.sqrt(1 - CI ** 2)[:, None] * e)
        vsoma += (kt / 60)[:, None] * (tips_old.mean(1) - soma)
        soma_new = push_soma(soma + vsoma * dt)
        vsoma = (soma_new - soma) / dt
        anchor = np.array(mo.anchor_tips)[phen] & (not mo.fixed_processes)
        if anchor.any():   # tips stay where they are; the soma moves into its processes
            vec = tips_old[anchor] - soma_new[anchor][:, None, :]
            ell[anchor] = np.clip(np.hypot(vec[..., 0], vec[..., 1]), mo.ell_min, None)
            phi[anchor] = np.arctan2(vec[..., 1], vec[..., 0])
            if mo.mechanics == "projected":
                # Reanchoring a moving soma can exceed a phenotype bound.
                ell[anchor] = allocate_length(ell[anchor], 0., l0[anchor], lmax[anchor], mo)
        soma = soma_new
        theta += np.sqrt(2 * dt / mo.tau_p) * rng.standard_normal(n)
        # ----- 6. tips cannot enter obstacles or leave the domain
        if not mo.fixed_processes:
            tips = tip_pos(soma, ell, phi)
            if len(obst):
                d = tips[:, :, None, :] - obst[None, None, :, :2]
                dist = np.hypot(d[..., 0], d[..., 1])
                pen = (obst[None, None, :, 2] - dist).max(2)
                hit = pen > 0
                ell[hit] = np.clip(ell[hit] - pen[hit] - 1.0, mo.ell_min, None)
                phi[hit] += rng.choice([-0.3, 0.3], hit.sum())
            c_, s_ = np.cos(phi), np.sin(phi)
            with np.errstate(divide="ignore"):
                lx = np.where(c_ < 0, (soma[:, 0:1] - 0.5) / -c_, (tp.Lx - 0.5 - soma[:, 0:1]) / np.maximum(c_, 1e-12))
                ly = np.where(s_ < 0, (soma[:, 1:2] - 0.5) / -s_, (tp.Ly - 0.5 - soma[:, 1:2]) / np.maximum(s_, 1e-12))
            ell = np.clip(np.minimum(ell, np.minimum(lx, ly)), mo.ell_min, None)
        # ----- 7. field
        comp = np.concatenate([soma[:, None, :], tip_pos(soma, ell, phi)], 1)
        fld.step(t, dt, comp.reshape(-1, 2), k_comp, soma, Q, mo.Q_tnf * mc.shed_rate(Y))
    out = {k: np.array(v) for k, v in rec.items()}
    out.update({f"field_{k}": np.array(v) for k, v in frec.items()})
    out.update(x=fld.x, y=fld.y, D=fld.D, obst=obst,
               events=np.array(events, float).reshape(-1, 4))
    return out


def _readouts_morpho(self, Y):
    mp = self.c.mp
    Akt, MLC = Y[:, self.iAkt], Y[:, self.iMLC]
    motor = mp.m0_motor + (1 - mp.m0_motor) * MLC / self.c.MLC_rest
    return dict(speed=(mp.v_basal + mp.v_max * Akt) * motor, Akt=Akt)


MorphoCells.readouts_morpho = _readouts_morpho

"""
Group migration of microglia along an ATP gradient (v0.1, 2026-12-18).

Agent-based model on a 2D path (a corridor). Every cell carries the full
single-cell signalling model from ../migration/migration_model.py
(P2X4 + P2X7 + Gq-P2Y -> Ca2+/IP3/ER/SOCE, and P2Y12/Gi -> LEGI -> PIP3 -> Akt,
Ca2+ -> MLC). The cells share one extracellular nucleotide field.

    ATP field   dA/dt = D_atp lap(A) - k_bg(A) A - sum_cells k_cd39 A  + S_src + S_cells
    ADP field   dB/dt = D_adp lap(B) + (ATP hydrolysis) - (ADP hydrolysis)
      * Source: a lesion / pipette disc held at A_src (Dirichlet) or a timed pulse.
      * Background ectonucleotidase (tissue/astrocyte CD39, NTPDase2) with
        Michaelis-Menten kinetics, ATP -> ADP -> AMP.
      * Cell-bound CD39 (microglia are the main CD39-expressing cells), deposited
        on each cell's footprint, so a cluster of cells eats into the gradient.
      * Optional ATP-induced ATP release by Ca2+-activated cells (pannexin-1 /
        lysosomal exocytosis), a relay that can extend the signal.

    Each cell reads ATP and ADP at its position, and the relative gradient of
    the P2Y12 agonist across its length, g = L_cell |grad(ADP + r ATP)| / (ADP + r ATP).
    The single-cell model turns these into speed and chemotactic index (CI).

    Motion (per macro step dt):
      v_i = speed_i * ( CI_i * u_grad + sqrt(1 - CI_i^2) * e(theta_i) )
      theta_i: persistent random heading, d theta = sqrt(2 / tau_p) dW
      So the mean directed velocity is speed * CI, as in the single-cell model.
      Crowding: cells are soft discs of radius R_cell; overlaps are removed by
      position relaxation (volume exclusion). Walls are reflecting.

Numerics (operator splitting, macro step dt_macro):
  1. Signalling of all cells: one batched ODE (cells x states), BDF with a
     block-diagonal Jacobian sparsity pattern, so the cost grows linearly with
     the number of cells. ATP/ADP/g are held at their values for the step.
  2. Field: implicit diffusion (sparse LU, factored once) + explicit
     reactions, sub-steps of dt_field.
  3. Cells move; overlaps are resolved.

Every motility and field parameter marked GUESS is a placeholder. The motility
parameters come from the single-cell v0.1 model and are themselves unfitted.
Units: um, s, uM (speeds reported in um/min).
"""
from __future__ import annotations

import os, sys, dataclasses
from dataclasses import dataclass, field
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "migration"))
from migration_model import load_default, MigParams, pole_excitation  # noqa: E402
from p2x_markov import F                                       # noqa: E402


# ============================================================================
# Parameters
# ============================================================================
@dataclass
class FieldParams:
    Lx: float = 600.0          # um, length of the path
    Ly: float = 240.0          # um, width of the path
    dx: float = 5.0            # um grid spacing
    D_atp: float = 250.0       # um^2/s effective diffusion (free 490 / tortuosity^2 ~ 2)   GUESS
    D_adp: float = 250.0       # um^2/s                                                   GUESS
    # background (tissue) ectonucleotidase, Michaelis-Menten
    Vbg_atp: float = 1.7       # uM/s -> k = V/Km = 0.1 /s, decay length sqrt(D/k) ~ 50 um  GUESS
                               # (slices: ATP lifetime ~0.2-1 s, Dunwiddie 1997, so tissue may be faster)
    Km_atp: float = 17.0       # uM (CD39, Kukulski 2005)
    Vbg_adp: float = 2.2       # uM/s -> k = 0.1 /s                                         GUESS
    Km_adp: float = 22.0       # uM
    # cell-bound CD39 (first order inside a cell's footprint)
    k_cd39_cell: float = 0.05  # 1/s inside the footprint                                GUESS
    # source: disc centred at (src_x, src_y)
    src_x: float = 0.0
    src_y: float = 120.0
    src_r: float = 20.0        # um
    A_src: float = 100.0       # uM ATP held in the source disc (lesion/pipette)           GUESS
    t_src_off: float = np.inf  # s, source switched off (lesion seals)
    # ATP-induced ATP release by cells (relay); 0 = off
    s_rel: float = 0.0         # uM/s inside the footprint at full activation             GUESS
    K_rel: float = 0.3         # uM cytosolic Ca2+ for half release                       GUESS
    n_rel: float = 2.0
    dt_field: float = 1.0      # s


@dataclass
class AgentParams:
    R_cell: float = 7.5        # um soma radius (volume exclusion)
    L_cell: float = 15.0       # um front-back distance for gradient sensing             GUESS
    tau_p: float = 300.0       # s heading persistence for the random part               GUESS
    g_max: float = 1.5         # cap on relative gradient (as in process_extension)
    n_relax: int = 4           # overlap relaxation sweeps per step


# ============================================================================
# Field
# ============================================================================
class NucleotideField:
    def __init__(self, fp: FieldParams):
        self.fp = fp
        self.nx = int(round(fp.Lx / fp.dx)) + 1
        self.ny = int(round(fp.Ly / fp.dx)) + 1
        self.x = np.linspace(0, fp.Lx, self.nx)
        self.y = np.linspace(0, fp.Ly, self.ny)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.src = ((self.X - fp.src_x) ** 2 + (self.Y - fp.src_y) ** 2) <= fp.src_r ** 2
        self.A = np.zeros((self.nx, self.ny))
        self.B = np.zeros((self.nx, self.ny))
        L = self._laplacian()
        n = self.nx * self.ny
        I = sp.identity(n, format="csc")
        self.solveA = spla.factorized((I - fp.dt_field * fp.D_atp * L).tocsc())
        self.solveB = spla.factorized((I - fp.dt_field * fp.D_adp * L).tocsc())

    def _laplacian(self):
        """5-point Laplacian with zero-flux (Neumann) walls."""
        def lap1(n, h):
            main = -2 * np.ones(n); main[0] = main[-1] = -1
            return sp.diags([np.ones(n - 1), main, np.ones(n - 1)], [-1, 0, 1]) / h ** 2
        h = self.fp.dx
        return (sp.kron(lap1(self.nx, h), sp.identity(self.ny)) +
                sp.kron(sp.identity(self.nx), lap1(self.ny, h))).tocsr()

    def footprint(self, pos, R):
        """Indicator (nx, ny, ncell) is heavy; return a summed map and per-cell masks lazily."""
        m = np.zeros((self.nx, self.ny))
        for (px, py) in pos:
            m += ((self.X - px) ** 2 + (self.Y - py) ** 2) <= R ** 2
        return m

    def step(self, t, dt, pos, Ca, R, Ca_rest=0.08):
        fp = self.fp
        cover = self.footprint(pos, R)
        rel_map = np.zeros_like(cover)
        if fp.s_rel > 0:
            act = Ca ** fp.n_rel / (Ca ** fp.n_rel + fp.K_rel ** fp.n_rel)
            base = Ca_rest ** fp.n_rel / (Ca_rest ** fp.n_rel + fp.K_rel ** fp.n_rel)
            for (px, py), a in zip(pos, act):
                rel_map += fp.s_rel * max(a - base, 0.0) * (((self.X - px) ** 2 + (self.Y - py) ** 2) <= R ** 2)
        nsub = max(1, int(round(dt / fp.dt_field)))
        for k in range(nsub):
            tk = t + k * fp.dt_field
            A, B = np.clip(self.A, 0, None), np.clip(self.B, 0, None)
            J1 = fp.Vbg_atp * A / (fp.Km_atp + A) + fp.k_cd39_cell * cover * A
            J2 = fp.Vbg_adp * B / (fp.Km_adp + B) + fp.k_cd39_cell * cover * B
            A = A + fp.dt_field * (rel_map - J1)
            B = B + fp.dt_field * (J1 - J2)
            on = tk < fp.t_src_off
            if on:
                A[self.src] = fp.A_src
            A = self.solveA(A.ravel()).reshape(A.shape)
            B = self.solveB(B.ravel()).reshape(B.shape)
            if on:
                A[self.src] = fp.A_src
            self.A, self.B = np.clip(A, 0, None), np.clip(B, 0, None)

    def sample(self, pos, w_atp):
        """Bilinear ATP, ADP at positions, and the gradient of ADP + w_atp*ATP."""
        G = self.B + w_atp * self.A
        gx, gy = np.gradient(G, self.fp.dx, self.fp.dx)
        out = []
        for F_ in (self.A, self.B, G, gx, gy):
            out.append(self._interp(F_, pos))
        return out

    def _interp(self, Fm, pos):
        h = self.fp.dx
        fx = np.clip(pos[:, 0] / h, 0, self.nx - 1.000001)
        fy = np.clip(pos[:, 1] / h, 0, self.ny - 1.000001)
        i, j = fx.astype(int), fy.astype(int)
        a, b = fx - i, fy - j
        return ((1 - a) * (1 - b) * Fm[i, j] + a * (1 - b) * Fm[i + 1, j] +
                (1 - a) * b * Fm[i, j + 1] + a * b * Fm[i + 1, j + 1])


# ============================================================================
# Batched single-cell signalling
# ============================================================================
class BatchedCells:
    """Vectorised copy of MicrogliaMigration.rhs_mig for n cells (inputs clamped)."""

    def __init__(self, cell):
        self.c = cell
        self.Ns = cell.N
        c = cell
        self.Q = [(c.sl4, c.m4.Q0, c.m4.Q1), (c.sl7, c.m7.Q0, c.m7.Q1), (c.sly, c.my.Q0, c.my.Q1)]
        self.Q12 = (c.m12.Q0, c.m12.Q1)
        cp = c.cp
        conv = 1e6 / (2 * F * cp.vol_pL * 1e-12) * cp.beta_free * cp.ext_ca
        gmax = lambda m: getattr(m, "gmax", getattr(m.params, "g", None))
        g4, g7 = gmax(c.m4) * c.m4.g_rel, gmax(c.m7) * c.m7.g_rel
        # free Ca2+ flux (uM/s) = P @ w
        self.w4 = -c.m4.params.Pf * g4 * (c.V - c.m4.params.E_rev) * cp.w_p2x4 * 1e-12 * conv
        self.w7 = -c.m7.params.Pf * g7 * (c.V - c.m7.params.E_rev) * cp.w_p2x7 * 1e-12 * conv

    def rhs(self, t, yflat, ATP, ADP, g):
        c, cp, mp, X = self.c, self.c.cp, self.c.mp, self.c.ix
        Y = yflat.reshape(-1, self.Ns)
        dY = np.zeros_like(Y)
        A_M = (ATP * 1e-6)[:, None]
        for sl, Q0, Q1 in self.Q:
            P = Y[:, sl]
            dY[:, sl] = P @ Q0 + A_M * (P @ Q1)
        G, IP3, Ca, CaER, h, s = (Y[:, k] for k in (c.iG, c.iIP3, c.iCa, c.iER, c.ih, c.iS))
        Ca = np.maximum(Ca, 1e-6)
        RA = Y[:, c.sly][:, c.my.idx["RA"]] * cp.w_p2y
        dY[:, c.iG] = cp.kG * RA * (1 - G) - cp.kGoff * G
        Gi_f, Gi_b = Y[:, X["Gi_f"]], Y[:, X["Gi_b"]]
        Gi_m = 0.5 * (Gi_f + Gi_b)
        fplc = Ca / (Ca + cp.K_plc_ca)
        dY[:, c.iIP3] = cp.v_plc * (G + mp.w_gi_plc * Gi_m) * fplc - cp.k_ip3 * (IP3 - cp.IP3_rest)
        m = IP3 / (IP3 + cp.d1); n = Ca / (Ca + cp.d5)
        Jrel = cp.v_ip3r * (m * n * h) ** 3 * (CaER - Ca)
        Jleak = cp.v_erleak * (CaER - Ca)
        Jserca = (1 - cp.serca_block) * cp.v_serca * Ca ** 2 / (cp.K_serca ** 2 + Ca ** 2)
        J4 = Y[:, c.sl4] @ self.w4
        J7 = Y[:, c.sl7] @ self.w7
        Jsoce = cp.ext_ca * cp.v_soce * s
        Jpmca = cp.v_pmca * Ca ** 2 / (cp.K_pmca ** 2 + Ca ** 2)
        dY[:, c.iCa] = Jrel + Jleak - Jserca + J4 + J7 + Jsoce + c.J_pmleak * (cp.ext_ca > 0) - Jpmca
        dY[:, c.iER] = cp.beta_er * (Jserca - Jrel - Jleak) / cp.c1
        dY[:, c.ih] = cp.a2 * (cp.d2 * (IP3 + cp.d1) / (IP3 + cp.d3) * (1 - h) - Ca * h)
        dY[:, c.iS] = (cp.K_soce ** cp.n_soce / (cp.K_soce ** cp.n_soce + CaER ** cp.n_soce) - s) / cp.tau_soce
        # P2Y12 front/back
        Ag = (ADP + mp.atp_rel * ATP) * 1e-6
        Af = (Ag * (1 + g / 2))[:, None]
        Ab = (Ag * np.maximum(1 - g / 2, 0.0))[:, None]
        Q0, Q1 = self.Q12
        Pf, Pb = Y[:, c.sl12f], Y[:, c.sl12b]
        dY[:, c.sl12f] = Pf @ Q0 + Af * (Pf @ Q1)
        dY[:, c.sl12b] = Pb @ Q0 + Ab * (Pb @ Q1)
        RAf, RAb = Pf[:, c.i_RA] * mp.w_p2y12, Pb[:, c.i_RA] * mp.w_p2y12
        dY[:, X["Gi_f"]] = mp.kGi * RAf * (1 - Gi_f) - mp.kGioff * Gi_f
        dY[:, X["Gi_b"]] = mp.kGi * RAb * (1 - Gi_b) - mp.kGioff * Gi_b
        I = Y[:, X["I"]]
        dY[:, X["I"]] = (Gi_m - I) / mp.tau_I
        fca = mp.f0_ca + (1 - mp.f0_ca) * Ca ** mp.n_ca_pi3k / (Ca ** mp.n_ca_pi3k + mp.K_ca_pi3k ** mp.n_ca_pi3k)
        act = mp.k_pi3k * fca * (1 - mp.pi3k_block)
        ef, eb = pole_excitation(Pf, Pb, Gi_f, Gi_b, mp)
        for side, Gi in (("PIP3_f", ef), ("PIP3_b", eb)):
            P = Y[:, X[side]]
            dY[:, X[side]] = act * Gi * (1 - P) - mp.k_pten * (I + mp.i0) * P
        PIP3_m = 0.5 * (Y[:, X["PIP3_f"]] + Y[:, X["PIP3_b"]])
        Akt = Y[:, X["Akt"]]
        dY[:, X["Akt"]] = mp.k_akt * PIP3_m * (1 - Akt) - mp.k_akt_off * Akt
        mlc_inf = Ca ** mp.n_mlck / (Ca ** mp.n_mlck + mp.K_mlck ** mp.n_mlck)
        dY[:, X["MLC"]] = (mlc_inf - Y[:, X["MLC"]]) / mp.tau_mlc
        dY[:, X["ATP"]] = 0.0
        dY[:, X["ADP"]] = 0.0
        return dY.ravel()

    def sparsity(self, n):
        return sp.block_diag([np.ones((self.Ns, self.Ns))] * n, format="csr")

    def advance(self, Y, dt, ATP, ADP, g, jac_sp):
        sol = solve_ivp(self.rhs, (0, dt), Y.ravel(), args=(ATP, ADP, g), method="BDF",
                        rtol=1e-5, atol=1e-8, jac_sparsity=jac_sp)
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.y[:, -1].reshape(Y.shape)

    def readouts(self, Y):
        """speed (um/min), CI, polarity, Ca, Akt for each cell."""
        mp, X = self.c.mp, self.c.ix
        f, b = Y[:, X["PIP3_f"]], Y[:, X["PIP3_b"]]
        pol = (f - b) / (f + b + 2 * mp.p_noise)
        Akt = Y[:, X["Akt"]]
        motor = mp.m0_motor + (1 - mp.m0_motor) * Y[:, X["MLC"]] / self.c.MLC_rest
        speed = (mp.v_basal + mp.v_max * Akt) * motor
        return dict(speed=speed, CI=np.tanh(mp.kappa * pol), polarity=pol,
                    Ca=Y[:, self.c.iCa], Akt=Akt)


# ============================================================================
# Group simulation
# ============================================================================
def seed_cells(n, x_range, fp: FieldParams, ap: AgentParams, rng):
    """Random non-overlapping positions inside x_range across the path width."""
    pos = []
    tries = 0
    while len(pos) < n and tries < 100000:
        tries += 1
        p = np.array([rng.uniform(*x_range), rng.uniform(ap.R_cell, fp.Ly - ap.R_cell)])
        if all(np.hypot(*(p - q)) >= 2.2 * ap.R_cell for q in pos):
            pos.append(p)
    return np.array(pos)


def resolve_overlaps(pos, fp, ap):
    R2 = 2 * ap.R_cell
    for _ in range(ap.n_relax):
        d = pos[:, None, :] - pos[None, :, :]
        r = np.hypot(d[..., 0], d[..., 1]) + np.eye(len(pos)) * 1e9
        ov = np.clip(R2 - r, 0, None)
        if not ov.any():
            break
        push = (d / r[..., None]) * (0.5 * ov)[..., None]
        pos = pos + push.sum(axis=1)
        pos[:, 0] = np.clip(pos[:, 0], ap.R_cell, fp.Lx - ap.R_cell)
        pos[:, 1] = np.clip(pos[:, 1], ap.R_cell, fp.Ly - ap.R_cell)
    return pos


def simulate_group(n_cells=40, T=3600.0, dt_macro=5.0, x_range=(250.0, 550.0),
                   fp: FieldParams = FieldParams(), ap: AgentParams = AgentParams(),
                   mp: MigParams = MigParams(), ca_kw=None, seed=0, save_every=30.0,
                   pos0=None, keep_src_clear=True, verbose=False):
    """Run the group model. Returns a dict of time series and snapshots."""
    rng = np.random.default_rng(seed)
    cell = load_default(mp, **(ca_kw or {}))
    bc = BatchedCells(cell)
    fld = NucleotideField(fp)
    pos = seed_cells(n_cells, x_range, fp, ap, rng) if pos0 is None else np.array(pos0, float)
    n = len(pos)
    theta = rng.uniform(0, 2 * np.pi, n)
    Y = np.tile(cell.y_rest, (n, 1))
    jac_sp = bc.sparsity(n)
    w_atp = mp.atp_rel
    rec = dict(t=[], pos=[], speed=[], CI=[], Ca=[], Akt=[], ATP=[], ADP=[], g=[],
               snap_t=[], snapA=[], snapB=[], snap_pos=[])
    nsteps = int(round(T / dt_macro))
    next_save = 0.0
    for k in range(nsteps + 1):
        t = k * dt_macro
        A_c, B_c, G_c, gx, gy = fld.sample(pos, w_atp)
        gnorm = np.hypot(gx, gy)
        g = np.minimum(ap.L_cell * gnorm / np.maximum(G_c, 1e-9), ap.g_max)
        g = np.where(G_c > 1e-9, g, 0.0)
        ro = bc.readouts(Y)
        if t >= next_save - 1e-9:
            rec["t"].append(t); rec["pos"].append(pos.copy())
            for key in ("speed", "CI", "Ca", "Akt"):
                rec[key].append(ro[key].copy())
            rec["ATP"].append(A_c.copy()); rec["ADP"].append(B_c.copy()); rec["g"].append(g.copy())
            rec["snap_t"].append(t); rec["snapA"].append(fld.A.copy()); rec["snapB"].append(fld.B.copy())
            rec["snap_pos"].append(pos.copy())
            next_save += save_every
            if verbose:
                print(f"t={t/60:5.1f} min  x_mean={pos[:,0].mean():6.1f}  CI={ro['CI'].mean():+.2f} "
                      f"speed={ro['speed'].mean():.2f}  Ca={1e3*ro['Ca'].mean():.0f} nM", flush=True)
        if k == nsteps:
            break
        # 1. signalling
        Y = bc.advance(Y, dt_macro, A_c, B_c, g, jac_sp)
        ro = bc.readouts(Y)
        # 2. field (cells hydrolyse / release at their current positions)
        fld.step(t, dt_macro, pos, ro["Ca"], ap.R_cell, cell.cp.Ca_rest)
        # 3. motion
        u = np.stack([gx, gy], 1) / np.maximum(gnorm, 1e-12)[:, None]
        u[gnorm < 1e-12] = 0.0
        CI = np.clip(ro["CI"], -1, 1)
        e = np.stack([np.cos(theta), np.sin(theta)], 1)
        v = (ro["speed"] / 60.0)[:, None] * (CI[:, None] * u + np.sqrt(1 - CI ** 2)[:, None] * e)
        pos = pos + v * dt_macro
        theta = theta + np.sqrt(2 * dt_macro / ap.tau_p) * rng.standard_normal(n)
        # walls: reflect heading
        hitx = (pos[:, 0] < ap.R_cell) | (pos[:, 0] > fp.Lx - ap.R_cell)
        hity = (pos[:, 1] < ap.R_cell) | (pos[:, 1] > fp.Ly - ap.R_cell)
        theta[hitx] = np.pi - theta[hitx]
        theta[hity] = -theta[hity]
        pos[:, 0] = np.clip(pos[:, 0], ap.R_cell, fp.Lx - ap.R_cell)
        pos[:, 1] = np.clip(pos[:, 1], ap.R_cell, fp.Ly - ap.R_cell)
        if keep_src_clear:   # cells cannot enter the lesion / pipette disc
            d = pos - np.array([fp.src_x, fp.src_y])
            r = np.hypot(d[:, 0], d[:, 1])
            inside = r < fp.src_r + ap.R_cell
            pos[inside] = np.array([fp.src_x, fp.src_y]) + d[inside] / np.maximum(r[inside], 1e-9)[:, None] * (fp.src_r + ap.R_cell)
        pos = resolve_overlaps(pos, fp, ap)
    out = {k: np.array(v) for k, v in rec.items()}
    out["x"], out["y"] = fld.x, fld.y
    out["src"] = (fp.src_x, fp.src_y, fp.src_r)
    return out

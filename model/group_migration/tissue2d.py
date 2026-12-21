"""
2D tissue version of the group-migration model (v0.2, 2026-12-18).

Ben's spec (2026-12-18):
  * 2D plane. One wall is the ATP source; ATP diffuses into the medium.
  * The medium is crowded (other cells, extracellular matrix, fluid), so ATP
    diffusion is slower than in free solution and not uniform.
  * Microglia are spread randomly and evenly, each one a point that carries the
    full P2X/P2Y kinetics (so the response has its real time delays).
  * Stimulated microglia release ATP, which recruits other cells.
  * Every wall other than the source removes ATP (absorbing / sink walls).

Field
-----
    dA/dt = div(D(x) grad A) - J_cd39(A) - sum_i k_i delta_i A + sum_i Q_i(t) delta_i
    dB/dt = div(D(x) grad B) + J_cd39(A) - J_cd39'(B) - sum_i k_i delta_i B
  * D(x) = D_free / tortuosity^2 * exp(sigma * Z(x) - sigma^2/2), Z a smooth
    Gaussian random field (correlation length corr_len). Obstacles (non-microglial
    cell bodies) are discs where D is reduced to D_obst_frac * D and microglia
    cannot enter. Face diffusivities use the harmonic mean, so flux is conserved.
  * Left wall: ATP held at A_src (Dirichlet). ADP there is free (zero flux).
    Other three walls: A = B = 0 (perfect sink; e.g. drainage to CSF/vessels).
  * Bulk ectonucleotidase (tissue CD39/NTPDase2) converts ATP -> ADP -> AMP.
  * Point cells: CD39 sink and ATP release are spread onto the 4 nearest grid
    nodes (bilinear weights), each cell acting on an effective area a_cell.

ATP release (recruitment)
-------------------------
Cytosolic Ca2+ from the full signalling model drives release through a delayed
activation r and a depletable releasable pool q (both per cell):
    act_inf = H(Ca) - H(Ca_rest),  H = Ca^n/(Ca^n + K_rel^n)
    dr/dt   = (act_inf - r) / tau_rel                 (pannexin-1 opening / exocytosis lag)
    Q       = Q_max * r * q                            (uM um^2 / s, into the 2D layer)
    dq/dt   = (1 - q) / tau_refill - Q / pool          (vesicle / ATP pool depletion)
The pool keeps the relay from running away and gives a refractory period.

Movement is the same as v0.1: v = speed*(CI*u_grad + sqrt(1-CI^2)*e(theta)).
Cells are points (no volume exclusion between microglia) but cannot enter obstacles.
All parameters marked GUESS are placeholders.
"""
from __future__ import annotations

import os, sys, dataclasses
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from group_model import BatchedCells, load_default, MigParams      # noqa: E402


@dataclass
class TissueParams:
    Lx: float = 600.0
    Ly: float = 400.0
    dx: float = 5.0
    # diffusion in a crowded medium
    D_free: float = 490.0       # um^2/s ATP in water (~4.9e-6 cm^2/s)
    tortuosity: float = 1.6     # brain ECS tortuosity ~1.5-1.7 (Sykova & Nicholson 2008)
    sigma_D: float = 0.5        # log-normal spread of local D                      GUESS
    corr_len: float = 25.0      # um correlation length of D heterogeneity         GUESS
    n_obst: int = 60            # non-microglial cell bodies (neurons, astrocytes)  GUESS
    r_obst: tuple = (6.0, 14.0) # um radius range
    D_obst_frac: float = 0.02   # D inside an obstacle relative to outside          GUESS
    # source and sinks
    A_src: float = 30.0         # uM ATP on the source wall (x = 0)                  GUESS
    t_src_off: float = np.inf
    # bulk ectonucleotidase
    Vbg_atp: float = 5.1        # uM/s, Km 17 -> k = 0.3 /s (decay length ~22 um)   GUESS
    Km_atp: float = 17.0
    Vbg_adp: float = 6.6        # uM/s, Km 22 -> k = 0.3 /s                         GUESS
    Km_adp: float = 22.0
    # point cells
    a_cell: float = 150.0       # um^2 effective area for CD39 per cell               GUESS
    k_cd39_cell: float = 0.05   # 1/s on that area                                   GUESS
    # ATP release by stimulated microglia
    Q_max: float = 0.0          # uM um^2/s per cell at full activation; 0 = off     GUESS
                                # (5000 used in the relay runs)
    K_rel: float = 0.2          # uM Ca for half activation                          GUESS
    n_rel: float = 4.0
    tau_rel: float = 20.0       # s activation lag                                   GUESS
    pool: float = 3.0e4         # uM um^2 releasable ATP per cell                    GUESS
    tau_refill: float = 600.0   # s                                                  GUESS
    dt_field: float = 1.0
    seed_tissue: int = 7


class TissueField:
    def __init__(self, tp: TissueParams):
        self.tp = tp
        h = tp.dx
        self.nx, self.ny = int(round(tp.Lx / h)) + 1, int(round(tp.Ly / h)) + 1
        self.x, self.y = np.linspace(0, tp.Lx, self.nx), np.linspace(0, tp.Ly, self.ny)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        rng = np.random.default_rng(tp.seed_tissue)
        D0 = tp.D_free / tp.tortuosity ** 2
        if tp.sigma_D > 0:
            Z = gaussian_filter(rng.standard_normal((self.nx, self.ny)), tp.corr_len / h, mode="wrap")
            Z /= Z.std()
            D = D0 * np.exp(tp.sigma_D * Z - tp.sigma_D ** 2 / 2)
        else:
            D = np.full((self.nx, self.ny), D0)
        self.obst = []
        mask = np.zeros_like(D, bool)
        for _ in range(tp.n_obst):
            r = rng.uniform(*tp.r_obst)
            cx, cy = rng.uniform(30, tp.Lx - 10), rng.uniform(10, tp.Ly - 10)
            self.obst.append((cx, cy, r))
            mask |= (self.X - cx) ** 2 + (self.Y - cy) ** 2 <= r ** 2
        D[mask] *= tp.D_obst_frac
        self.D, self.mask = D, mask
        # boundary sets
        self.src = np.zeros_like(mask); self.src[0, :] = True
        self.sink = np.zeros_like(mask); self.sink[-1, :] = self.sink[:, 0] = self.sink[:, -1] = True
        self.sink &= ~self.src
        L = self._laplacian(D)
        n = self.nx * self.ny
        fixedA = (self.src | self.sink).ravel()
        fixedB = self.sink.ravel()     # ADP: sink walls fixed at 0; source wall zero-flux
        self.solveA = self._factor(L, fixedA)
        self.solveB = self._factor(L, fixedB)
        self.A = np.zeros_like(D); self.B = np.zeros_like(D)

    def _laplacian(self, D):
        """Conservative variable-coefficient Laplacian, harmonic-mean faces, zero flux outside."""
        h2 = self.tp.dx ** 2
        idx = np.arange(self.nx * self.ny).reshape(self.nx, self.ny)
        rows, cols, vals = [], [], []
        for (a, b, Da, Db) in [(idx[:-1, :], idx[1:, :], D[:-1, :], D[1:, :]),
                               (idx[:, :-1], idx[:, 1:], D[:, :-1], D[:, 1:])]:
            Df = (2 * Da * Db / (Da + Db)).ravel() / h2
            a, b = a.ravel(), b.ravel()
            rows += [a, b, a, b]; cols += [b, a, a, b]; vals += [Df, Df, -Df, -Df]
        n = self.nx * self.ny
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

    def _factor(self, L, fixed):
        L = L.tolil()
        for i in np.where(fixed)[0]:
            L.rows[i] = []; L.data[i] = []
        M = sp.identity(L.shape[0], format="csr") - self.tp.dt_field * L.tocsr()
        return spla.factorized(M.tocsc())

    def weights(self, pos):
        """Bilinear node indices and weights (n, 4)."""
        h = self.tp.dx
        fx = np.clip(pos[:, 0] / h, 0, self.nx - 1.000001)
        fy = np.clip(pos[:, 1] / h, 0, self.ny - 1.000001)
        i, j = fx.astype(int), fy.astype(int)
        a, b = fx - i, fy - j
        I = np.stack([i, i + 1, i, i + 1], 1); J = np.stack([j, j, j + 1, j + 1], 1)
        W = np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], 1)
        return I, J, W

    def deposit(self, pos, vals):
        I, J, W = self.weights(pos)
        m = np.zeros_like(self.A)
        np.add.at(m, (I.ravel(), J.ravel()), (W * vals[:, None]).ravel())
        return m / self.tp.dx ** 2

    def step(self, t, dt, pos, Q):
        tp = self.tp
        kcell = self.deposit(pos, np.full(len(pos), tp.k_cd39_cell * tp.a_cell))   # 1/s per node
        rel = self.deposit(pos, Q)                                                   # uM/s per node
        for k in range(max(1, int(round(dt / tp.dt_field)))):
            on = (t + k * tp.dt_field) < tp.t_src_off
            A, B = self.A, self.B
            J1 = tp.Vbg_atp * A / (tp.Km_atp + A) + kcell * A
            J2 = tp.Vbg_adp * B / (tp.Km_adp + B) + kcell * B
            A = np.clip(A + tp.dt_field * (rel - J1), 0, None)
            B = np.clip(B + tp.dt_field * (J1 - J2), 0, None)
            A[self.src] = tp.A_src if on else 0.0
            A[self.sink] = 0.0; B[self.sink] = 0.0
            self.A = np.clip(self.solveA(A.ravel()).reshape(A.shape), 0, None)
            self.B = np.clip(self.solveB(B.ravel()).reshape(B.shape), 0, None)

    def sample(self, pos, w_atp):
        G = self.B + w_atp * self.A
        gx, gy = np.gradient(G, self.tp.dx, self.tp.dx)
        I, J, W = self.weights(pos)
        return [(F[I, J] * W).sum(1) for F in (self.A, self.B, G, gx, gy)]

    def push_out(self, pos):
        for cx, cy, r in self.obst:
            d = pos - (cx, cy); rr = np.hypot(d[:, 0], d[:, 1])
            ins = rr < r
            pos[ins] = np.array([cx, cy]) + d[ins] / np.maximum(rr[ins], 1e-9)[:, None] * r
        return pos


def simulate_tissue(n_cells=80, T=3600.0, dt_macro=5.0, tp: TissueParams = TissueParams(),
                    mp: MigParams = MigParams(), ca_kw=None, L_cell=15.0, tau_p=300.0,
                    g_max=1.5, seed=0, save_every=60.0, verbose=False):
    rng = np.random.default_rng(seed)
    cell = load_default(mp, **(ca_kw or {}))
    bc = BatchedCells(cell)
    fld = TissueField(tp)
    # random, even spread: jittered grid (stratified) outside obstacles
    nxc = int(round(np.sqrt(n_cells * tp.Lx / tp.Ly))); nyc = int(np.ceil(n_cells / nxc))
    gx_, gy_ = np.meshgrid((np.arange(nxc) + 0.5) / nxc * tp.Lx, (np.arange(nyc) + 0.5) / nyc * tp.Ly, indexing="ij")
    pos = np.stack([gx_.ravel(), gy_.ravel()], 1)[:n_cells]
    pos += rng.uniform(-0.4, 0.4, pos.shape) * np.array([tp.Lx / nxc, tp.Ly / nyc])
    pos = fld.push_out(pos)
    n = len(pos)
    theta = rng.uniform(0, 2 * np.pi, n)
    Y = np.tile(cell.y_rest, (n, 1)); jac = bc.sparsity(n)
    r_act = np.zeros(n); q = np.ones(n)
    H = lambda c: c ** tp.n_rel / (c ** tp.n_rel + tp.K_rel ** tp.n_rel)
    H0 = H(cell.cp.Ca_rest)
    rec = {k: [] for k in ("t", "pos", "speed", "CI", "Ca", "Akt", "ATP", "ADP", "Q", "pool", "snapA", "snapB")}
    nsteps = int(round(T / dt_macro)); next_save = 0.0
    for k in range(nsteps + 1):
        t = k * dt_macro
        A_c, B_c, G_c, gx, gy = fld.sample(pos, mp.atp_rel)
        gn = np.hypot(gx, gy)
        g = np.where(G_c > 1e-9, np.minimum(L_cell * gn / np.maximum(G_c, 1e-9), g_max), 0.0)
        ro = bc.readouts(Y)
        Q = tp.Q_max * r_act * q
        if t >= next_save - 1e-9:
            for key, v in (("t", t), ("pos", pos.copy()), ("speed", ro["speed"]), ("CI", ro["CI"]), ("Ca", ro["Ca"]),
                           ("Akt", ro["Akt"]), ("ATP", A_c), ("ADP", B_c), ("Q", Q), ("pool", q.copy()),
                           ("snapA", fld.A.copy()), ("snapB", fld.B.copy())):
                rec[key].append(np.copy(v))
            next_save += save_every
            if verbose:
                print(f"t={t/60:5.1f}  x={pos[:,0].mean():5.0f}  CI={np.median(ro['CI']):+.2f}  "
                      f"Ca={1e3*ro['Ca'].mean():.0f} nM  releasing={(Q > 0.05*max(tp.Q_max,1e-9)).sum()}", flush=True)
        if k == nsteps:
            break
        Y = bc.advance(Y, dt_macro, A_c, B_c, g, jac)
        ro = bc.readouts(Y)
        # release state (exact exponential update for r, explicit for q)
        act = np.clip(H(ro["Ca"]) - H0, 0, None) / (1 - H0)
        r_act = act + (r_act - act) * np.exp(-dt_macro / tp.tau_rel)
        Q = tp.Q_max * r_act * q
        q = np.clip(q + dt_macro * ((1 - q) / tp.tau_refill - Q / tp.pool), 0, 1)
        fld.step(t, dt_macro, pos, Q)
        u = np.stack([gx, gy], 1) / np.maximum(gn, 1e-12)[:, None]; u[gn < 1e-12] = 0
        CI = np.clip(ro["CI"], -1, 1)
        e = np.stack([np.cos(theta), np.sin(theta)], 1)
        pos = pos + (ro["speed"] / 60)[:, None] * (CI[:, None] * u + np.sqrt(1 - CI ** 2)[:, None] * e) * dt_macro
        theta += np.sqrt(2 * dt_macro / tau_p) * rng.standard_normal(n)
        hx = (pos[:, 0] < 0) | (pos[:, 0] > tp.Lx); hy = (pos[:, 1] < 0) | (pos[:, 1] > tp.Ly)
        theta[hx] = np.pi - theta[hx]; theta[hy] = -theta[hy]
        pos[:, 0] = np.clip(pos[:, 0], 1.0, tp.Lx - 1.0); pos[:, 1] = np.clip(pos[:, 1], 1.0, tp.Ly - 1.0)
        pos = fld.push_out(pos)
    out = {k: np.array(v) for k, v in rec.items()}
    out.update(x=fld.x, y=fld.y, D=fld.D, obst=np.array(fld.obst))
    return out

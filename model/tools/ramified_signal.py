"""Conservative surface signaling on six primaries and up to six side branches."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from emergence_signal import Membrane, MovingMembrane


SOURCES = ("ramified_signal.c", "emergence_signal.c", "hierarchy_expression.c",
           "arm_signals.c", "sensitivity_kernels.c")
ANCHOR = 8 + 10*np.arange(6)
TIPS = np.r_[np.arange(0, 61, 10), np.arange(63, 79, 3)]


@lru_cache(None)
def library():
    root = Path(os.getenv("LOCALAPPDATA", tempfile.gettempdir()))/"MicrogliaModels/validation-build"
    root.mkdir(parents=True, exist_ok=True)
    sources = {k:Path(__file__).with_name(k).read_bytes() for k in SOURCES}
    digest = sha256(b"".join(sources.values())).hexdigest()[:24]
    dest = root/("ramified-"+digest+(".dll" if os.name == "nt" else ".so"))
    if not dest.exists():
        compiler = os.getenv("CC") or shutil.which("cc") or str(root/"ziglang/zig.exe")
        cmd, env = [compiler], os.environ.copy()
        if Path(compiler).stem == "zig":
            cmd.append("cc")
            env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(root/"cache"))
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            for name, data in sources.items():
                (Path(tmp)/name).write_bytes(data)
            subprocess.run(cmd+["-O3", "-std=c99", "-ffp-contract=off", "-fPIC", "-shared",
                                SOURCES[0], "-lm", "-o", dest.name], cwd=tmp, env=env, check=True)
            try:
                os.link(Path(tmp)/dest.name, dest)
            except FileExistsError:
                pass
    dll = ct.CDLL(str(dest))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    dll.ramified_step.argtypes = [ct.c_int]*2 + [ptr]*16
    dll.ramified_step.restype = ct.c_int
    return dll


class TreeMembrane(MovingMembrane):
    """Sites 0–60 retain the original layout. Daughter j uses 61+3j through 63+3j.

    Daughters are initially absent. The caller supplies their lengths in µm,
    and ATP and ADP in µM at 1/6, 1/2 and 1 of their current length. A zero
    length returns the local inventory to primary bin 8 before the next step.
    """
    def __init__(self, mp, mo, expr, ell, dose, cfg=Membrane()):
        if cfg.bins != 10 or cfg.area_power != 1.:
            raise ValueError("Tree geometry requires ten fixed-width primary bins")
        super().__init__(mp, mo, expr, ell, dose, cfg)
        self.branch_step = library().ramified_step
        self.pop = np.pad(self.pop, ((0,0), (0,18), (0,0)))
        self.area = np.pad(self.area, ((0,0), (0,18)))
        self.dx = np.pad(self.dx, ((0,0), (0,18)))
        self.loc = np.r_[self.loc, np.full(18, self.loc[1])]
        self.ligand = np.empty((self.n, 79, 2))
        self.extra = np.zeros((self.n, 6, 2))  # Local Gi, PIP3.
        self.active = np.zeros((self.n, 6), dtype=bool)
        self._readout()

    def _geometry_change(self, ell, d):
        """Birth spreads anchor counts at equal density. Death reverses the transfer."""
        self.area[:, :61], self.dx[:, :61] = self.geometry(ell)
        self.dx[:, 61:] = np.repeat(d/3., 3, axis=1)
        daughter_area = self.share*(d/self.initial)
        self.area[:, 61:] = np.repeat(daughter_area/3., 3, axis=1)
        present = d > 0.
        changed = present != self.active
        if changed.any():
            branch = self.pop[:, 61:].reshape(self.n, 6, 3, 14)
            c, j = np.nonzero(changed)
            a = ANCHOR[j]
            # For a disappearing daughter this adds all 14 state counts to
            # the anchor. At birth its three old bins are identically zero.
            inventory = self.pop[c, a] + branch[c, j].sum(axis=1)
            area = daughter_area[c, j]
            ratio = area/(area+self.area[c, a])
            moved = inventory*ratio[:, None]
            self.pop[c, a] = inventory-moved
            branch[c, j] = moved[:, None, :]/3.
            self.extra[c, j] = 0.
        self.active = present

    def _readout(self):
        sites = self.pop[:, TIPS, :4]
        anchor = self.pop[:, ANCHOR, :2]
        self.anchor = anchor[..., 1]/anchor.sum(-1)
        self.pip = np.column_stack((self.y[:, 37:81:7], self.extra[..., 1]))
        area = self.area[:, TIPS]
        mask = area > 0.
        responsive = sites[..., :2].sum(-1)
        if np.any(responsive[mask] <= 0.):
            raise ArithmeticError("Empty responsive P2Y12 population")
        self.occ = np.divide(sites[..., 1], responsive, out=np.zeros_like(area), where=mask)
        self.surface12 = np.divide(sites.sum(-1), area, out=np.zeros_like(area), where=mask)
        if (not all(np.isfinite(v).all() for v in (self.anchor, self.pip, self.occ, self.surface12))
                or self.pip.min() < -1.e-10 or self.pip.max() > 1.+1.e-10):
            raise ArithmeticError("Invalid tree receptor output")

    def __call__(self, ell, smp, sample, d, branch_ligand):
        ell = np.asarray(ell, dtype=float)
        d = np.asarray(d, dtype=float)
        if (d.shape != (self.n, 6) or not np.isfinite(d).all() or d.min()<0. or d.max()>15.+1.e-10
                or np.any((d>0.) & (d<1.e-100))):
            raise ValueError("Expected zero or a positive daughter length up to 15 µm")
        self.exposed(ell)
        a, b = sample(self.mid)
        av, bv = map(np.asarray, branch_ligand)
        if av.shape != (self.n, 6, 3) or bv.shape != av.shape:
            raise ValueError("Expected daughter ATP and ADP with shape (cells, 6, 3)")
        for s, (site, main, side) in enumerate(((smp["A"], a, av), (smp["B"], b, bv))):
            self.ligand[:, 0, s] = site[:, 0]
            self.ligand[:, 1:61, s] = main.reshape(self.n, 60)
            self.ligand[:, 61:, s] = np.where(d[...,None]>0., side, 0.).reshape(self.n,18)
        self.ligand /= self.scale
        if (not np.isfinite(self.ligand).all() or self.ligand.min()<0.
                or self.ligand[..., 0].max()>1000.000001
                or (self.ligand[..., 1]+.01*self.ligand[..., 0]).max()>1000.000001):
            raise ValueError("Concentration outside lookup range")
        # Preserve the inherited effective ATP rule. Daughter tips take
        # a length-proportional share of the process component only.
        total = ell.sum(1, keepdims=True)+d.sum(1, keepdims=True)
        process = ((ell/total)*smp["A"][:, 1:]).sum(1)
        process += ((d/total)*np.where(d>0., av[..., -1], 0.)).sum(1)
        eff = (.4*smp["A"][:, 0]+.6*process)/self.scale
        if not np.isfinite(eff).all() or eff.min()<0. or eff.max()>1000.000001:
            raise ValueError("Invalid effective ATP")
        self._geometry_change(ell, d)
        rc = self.branch_step(self.n, self.cfg.substeps, *self.tables,
                              self.parameters, self.expr, eff, self.ligand, self.area, self.dx,
                              self.y, self.pop, self.pool, self.extra)
        if rc:
            raise ArithmeticError(f"Tree chemistry failed with status {rc}")
        counts = self.counts()
        error = np.abs(counts.sum(1)+self.pool-(1.+self.cfg.reserve)).max()
        self.mass_error = max(self.mass_error, error)
        if (not np.isfinite(error) or error>1.e-8 or self.pop.min() < -1.e-12
                or self.pool.min()<0. or not np.isfinite(self.y).all()
                or not np.isfinite(self.extra).all()):
            raise ArithmeticError("Invalid tree count, state or receptor balance")
        self._readout()
        pip = self.pip[:, 1:7]
        return pip/(pip+self.mo.K_a), np.zeros_like(pip)

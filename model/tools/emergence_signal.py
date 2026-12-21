"""Moving, mass-conserving membrane coupled to microglial Gi/PIP3 and calcium."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import ctypes as ct
import os
import shutil
import subprocess
import tempfile
import numpy as np

import priority60 as p
from morpho import MorphoCells, load_default
from tip_screen import _transition


@dataclass(frozen=True)
class Membrane:
    # Exploratory assumptions. Counts are expressed in initial surface pools.
    D12: float = .01
    D4: float = .020
    capture: float = 2.
    recycle12: float = 1./600.
    recycle4: float = 1./10800.
    reserve: float = .5
    process_fraction: float = .85
    area_power: float = 1.
    bins: int = 10
    substeps: int = 10

    def __post_init__(self):
        if (not np.isfinite(list(vars(self).values())).all() or
                min(self.D12, self.D4, self.capture, self.recycle12, self.recycle4) < 0 or
                self.reserve <= 0 or not 0 < self.process_fraction < 1 or
                not 0 <= self.area_power <= 1 or not isinstance(self.bins, int)
                or not 2 <= self.bins <= 20 or self.substeps not in (5, 10, 25, 50)):
            raise ValueError("Invalid membrane or solver parameters")


@lru_cache(None)
def library():
    """Build in a local cache. The existing signal and geometry libraries are untouched."""
    base = Path(os.getenv("LOCALAPPDATA", tempfile.gettempdir()))/"MicrogliaModels/validation-build"
    base.mkdir(parents=True, exist_ok=True)
    names = ("emergence_signal.c", "hierarchy_expression.c", "arm_signals.c", "sensitivity_kernels.c")
    sources = {name: Path(__file__).with_name(name).read_bytes() for name in names}
    digest = sha256(b"".join(sources.values())).hexdigest()[:24]
    dest = base/("membrane-"+digest+(".dll" if os.name == "nt" else ".so"))
    if not dest.exists():
        compiler = os.getenv("CC") or shutil.which("cc") or str(base/"ziglang/zig.exe")
        command, env = [compiler], os.environ.copy()
        if Path(compiler).stem == "zig":
            command.append("cc")
            env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(base/"cache"))
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            for name, data in sources.items():
                (Path(tmp)/name).write_bytes(data)
            subprocess.run(command+["-O3", "-std=c99", "-ffp-contract=off", "-fPIC", "-shared",
                                   names[0], "-lm", "-o", dest.name], cwd=tmp, env=env, check=True)
            try:
                os.link(Path(tmp)/dest.name, dest)
            except FileExistsError:
                pass
    dll = ct.CDLL(str(dest))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    dll.membrane_step.argtypes = [ct.c_int]*3 + [ptr]*15
    dll.membrane_step.restype = ct.c_int
    return dll


@lru_cache(None)
def lookup(substeps, scale):
    mp = p.f.params("adapted")
    cell = load_default(mp)
    mc = MorphoCells(cell, p.f.projected_params())
    grid = p.f.sr.GRID*scale
    tables = []
    for ch in (cell.m4, cell.m7, cell.my, cell.m12):
        t = _transition(ch, grid, 5./substeps)
        if t.min() < -1.e-10 or abs(t.sum(-1)-1.).max() > 1.e-8:
            raise ArithmeticError("Invalid transition matrices")
        t = t.clip(min=0.)
        t /= t.sum(-1, keepdims=True)
        tables.append(t.reshape(len(grid), -1))
    pars = np.array([getattr(mp, k, p.f.sr.NOMINAL[k]) for k in p.f.sr.PARAMETER_ORDER], float)
    weights = np.r_[mc.w4, mc.w7, mc.g7, cell.J_pmleak]
    if (len(weights) != 35 or len(mc.y_rest) != 88 or
            cell.m4.states[4:6] != ["O2", "O3"] or cell.i_RA != 1):
        raise ValueError("Unexpected model layout")
    return pars, np.hstack(tables[:3]), tables[0], tables[3], weights, mc.y_rest


class MovingMembrane:
    """Material surface bins, one soma and a separate internal pool per species.

    Ligands are read from the live field. The terminal bin always occupies the
    last tenth of each arm. It uses the same endpoint sample as the motor.
    Whole-cell P2X7 and Gq keep the legacy effective ATP convention.
    """
    def __init__(self, mp, mo, expr, ell, dose, cfg=Membrane()):
        self.cfg, self.mo = cfg, mo
        if mp != p.f.params("adapted") or mo.K != 6 or mo.w_soma_atp != .4:
            raise ValueError("Use the adapted six-arm preset")
        self.expr = np.ascontiguousarray(expr, dtype=float)
        self.n = len(expr)
        if (self.n == 0 or self.expr.shape != (self.n,) or np.any(self.expr <= 0.) or
                not np.isfinite(self.expr).all() or ell.shape != (self.n, 6)):
            raise ValueError("Invalid starting geometry or expression")
        self.scale = 10. if dose > 1000 else 1.
        self.tables = lookup(cfg.substeps, self.scale)
        self.step = library().membrane_step
        self.parameters = np.array([cfg.D12, cfg.D4, cfg.capture, cfg.recycle12,
                                    cfg.recycle4, cfg.reserve, cfg.process_fraction], float)
        self.fraction = np.r_[np.full(cfg.bins-1, .9/(cfg.bins-1)), .1]
        self.mid = np.cumsum(self.fraction)-.5*self.fraction
        self.mid[-1] = 1.
        self.initial = self.exposed(ell)
        self.share = .6*self.initial/self.initial.sum(axis=1, keepdims=True)
        self.area, self.dx = self.geometry(ell)
        self.ligand = np.empty((*self.area.shape, 2))
        self.rest = self.tables[-1]
        self.y = np.tile(self.rest, (self.n, 1))
        self.pool = np.full((self.n, 2), cfg.reserve, float)
        self.pop = np.empty((*self.area.shape, 14))
        self.loc = np.full(self.area.shape[1], cfg.process_fraction/.6)
        self.loc[0] = (1.-cfg.process_fraction)/.4
        self.pop[:, :, :4] = (self.area*self.loc)[..., None]*self.rest[32:36]
        self.pop[:, :, 4:] = self.area[..., None]*self.rest[:10]
        self.mass_error = 0.
        self.history = []

    def exposed(self, ell):
        # Keep a small terminal patch even for a fully withdrawn shaft.
        if ell.shape != (self.n, 6) or not np.isfinite(ell).all() or np.any(ell <= 0):
            raise ValueError("Invalid shaft lengths")
        return np.maximum(.5, ell-self.mo.R_soma)

    def geometry(self, ell):
        length = self.exposed(ell)
        area = self.share*(length/self.initial)**self.cfg.area_power
        def bins(soma, per_arm):
            return np.column_stack((np.full(self.n, soma),
                                    (per_arm[..., None]*self.fraction).reshape(self.n, -1)))
        return bins(.4, area), bins(0., length)

    def counts(self):
        return np.stack([self.pop[:, :, :4].sum(-1), self.pop[:, :, 4:].sum(-1)], axis=-1)

    def __call__(self, ell, smp, shaft_sample):
        self.area, self.dx = self.geometry(ell)
        a, b = shaft_sample(self.mid)
        self.ligand[:, 0, 0] = smp["A"][:, 0]
        self.ligand[:, 0, 1] = smp["B"][:, 0]
        self.ligand[:, 1:, 0] = a.reshape(self.n, -1)
        self.ligand[:, 1:, 1] = b.reshape(self.n, -1)
        self.ligand /= self.scale
        if (not np.isfinite(self.ligand).all() or self.ligand.min() < 0 or
                self.ligand[:, :, 0].max() > 1000.000001 or
                (self.ligand[:, :, 1]+.01*self.ligand[:, :, 0]).max() > 1000.000001):
            raise ValueError("Concentration outside lookup range")
        w = ell/ell.sum(1, keepdims=True)
        eff = (.4*smp["A"][:, 0]+.6*(w*smp["A"][:, 1:]).sum(1))/self.scale
        if (eff.shape != (self.n,) or not np.isfinite(eff).all() or
                eff.min() < 0 or eff.max() > 1000.000001):
            raise ValueError("Invalid effective ATP")
        rc = self.step(self.n, self.cfg.bins, self.cfg.substeps, *self.tables,
                       self.parameters, self.expr, eff, self.ligand, self.area, self.dx,
                       self.y, self.pop, self.pool)
        if rc:
            raise ArithmeticError(f"Membrane step failed with status {rc}")
        surface = self.counts()
        error = np.abs(surface.sum(1)+self.pool-(1.+self.cfg.reserve)).max()
        self.mass_error = max(self.mass_error, error)
        if (not np.isfinite(error) or error > 1.e-8 or self.pop.min() < -1.e-12
                or self.pool.min() < 0 or not np.isfinite(self.y).all()):
            raise ArithmeticError("Invalid compartment count, signal or receptor mass balance")
        sl = slice(None, None, self.cfg.bins)
        density = surface[:, sl]/self.area[:, sl, None]
        density[..., 0] /= self.loc[sl]
        self.history.append((density, self.pool.copy(), self.y[:, 28].copy()))
        pip = self.y[:, 44:81:7]
        if pip.min() < -1.e-10 or pip.max() > 1.+1.e-10:
            raise ArithmeticError("Invalid tip PIP3")
        return pip/(pip+self.mo.K_a), np.zeros_like(pip)

    def diagnostics(self):
        density, pool, ca = map(np.asarray, zip(*self.history))
        return dict(density=density, pool=pool, calcium=ca, mass_error=self.mass_error)

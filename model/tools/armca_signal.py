"""Tip calcium microdomains for release only. The shared chemistry is unchanged."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from ramified_signal import Membrane, TreeMembrane, TIPS

SOURCES = ("armca_signal.c", "sensitivity_kernels.c")


@lru_cache(None)
def library():
    root = Path(os.getenv("LOCALAPPDATA", tempfile.gettempdir()))/"MicrogliaModels/validation-build"
    root.mkdir(parents=True, exist_ok=True)
    sources = {k:Path(__file__).with_name(k).read_bytes() for k in SOURCES}
    digest = sha256(b"".join(sources.values())).hexdigest()[:24]
    dest = root/("armca-"+digest+(".dll" if os.name == "nt" else ".so"))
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
    dll.armca_step.argtypes = [ct.c_int, ct.c_double, ct.c_double] + [ptr]*3
    dll.armca_step.restype = ct.c_int
    return dll


class ArmSignal(TreeMembrane):
    """Integrate a separate six-state Ca block for each currently present tip.

    The first six columns are primaries and the next six are daughters.
    Gq and P2X7 are shared. P2X4 uses the local fraction in each channel
    state and the inherited influx coefficients. Only the release gate reads
    the local Ca state. Neither the bulk signal nor the motor reads it directly.
    """
    def __init__(self, mp, mo, expr, ell, dose, cfg=Membrane(), *, tau=5.):
        if not np.isfinite(tau) or tau < .1:
            raise ValueError("Bulk relaxation time must be at least the 0.1 s calcium step")
        super().__init__(mp, mo, expr, ell, dose, cfg)
        self.tau = float(tau)
        self.local_step = library().armca_step
        self._local = np.zeros((self.n,12,6))
        self._local[:,:6] = self.rest[26:32]
        self.local_ca = self._local[...,2].copy()
        drives = self._inputs()
        self.local_gi = drives[...,1].copy()
        self.local_j4 = drives[...,2].copy()

    def _inputs(self):
        w = self.tables[-2]
        channels = self.pop[:,TIPS[1:],4:]
        amount = channels.sum(-1)
        j4 = channels@w[:10]
        drive = np.empty((self.n,12,5))
        drive[...,0] = self.y[:,23,None]
        drive[:,:6,1] = self.y[:,43:81:7]
        drive[:,6:,1] = self.extra[...,0]
        drive[...,2] = np.divide(j4,amount,out=np.zeros_like(j4),where=amount>0.)
        drive[...,3] = (self.y[:,10:22]@w[10:22])[:,None]
        drive[...,4] = self.y[:,28,None]
        return drive

    def _geometry_change(self, ell, d):
        # Capture the pre-reaction drives after the conservative transfer at
        # birth. Start each new Ca block from the parent before either advances.
        prior = self.active
        super()._geometry_change(ell,d)
        born = self.active & ~prior
        self._local[:,6:][~self.active] = 0.
        self._local[:,6:][born] = self._local[:,:6][born]
        self._before = self._inputs()

    def __call__(self, ell, smp, sample, d, branch_ligand):
        result = super().__call__(ell,smp,sample,d,branch_ligand)
        after = self._inputs()
        rc = self.local_step(12*self.n,self.tau,self.tables[-2][34],
                             self._before,after,self._local)
        if rc:
            raise ArithmeticError(f"Invalid local calcium state ({rc})")
        self.local_ca = self._local[...,2].copy()
        self.local_gi = after[...,1].copy()
        self.local_j4 = after[...,2].copy()
        return result

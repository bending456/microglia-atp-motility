"""Clearance for one optional, co-rotating daughter per straight primary."""
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


@lru_cache(None)
def backend():
    raw = Path(__file__).with_suffix(".c").read_bytes()
    root = Path(os.getenv("LOCALAPPDATA", tempfile.gettempdir()))/"MicrogliaModels"/"validation-build"
    root.mkdir(parents=True, exist_ok=True)
    ext = ".dll" if os.name == "nt" else ".so"
    lib = root/("branches-"+sha256(raw).hexdigest()[:24]+ext)
    if not lib.exists():
        cc = os.getenv("CC") or shutil.which("cc") or str(root/"ziglang/zig.exe")
        env, cmd = os.environ.copy(), [cc]
        if Path(cc).stem == "zig":
            cmd.append("cc")
            env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(root/"cache"))
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            (Path(tmp)/"guard.c").write_bytes(raw)
            subprocess.run(cmd+["-O3", "-std=c99", "-ffp-contract=off", "-fPIC",
                                "-shared", "guard.c", "-lm", "-o", lib.name],
                           cwd=tmp, env=env, check=True)
            try:
                os.link(Path(tmp)/lib.name, lib)
            except FileExistsError:
                pass
    dll = ct.CDLL(str(lib))
    f = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    counter = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    dll.guard.argtypes = [ct.c_int, ct.c_int]+[f]*7+[counter]
    dll.guard.restype = ct.c_int
    return dll


def endpoints(offsets, d, angle):
    """Return junction and tip offsets in µm. Last vector dimension is xy."""
    p = np.asarray(offsets, dtype=float)
    if p.shape[-1:] != (2,):
        raise ValueError("Expected xy offsets")
    length = np.linalg.norm(p, axis=-1, keepdims=True)
    if (length <= 0).any():
        raise ValueError("A primary shaft must have a direction")
    u = p/length
    base = .75*p+1.25*u
    direction = np.cos(angle)[..., None]*u+np.sin(angle)[..., None]*np.stack(
        (-u[..., 1], u[..., 0]), axis=-1)
    return base, base+np.asarray(d)[..., None]*direction


COUNTERS = ("growth_blocked", "prune_attempts", "backtracks", "speed_limits",
            "budget_limits", "frozen", "passes")


def _call(soma, old, new, d_old, d_goal, angle, caps, stats, check):
    args = [np.ascontiguousarray(z, dtype=float)
            for z in (soma, old, new, d_old, d_goal, angle, caps)]
    n = args[0].shape[0] if args[0].ndim == 2 else 0
    shapes = [(n, 2)]+[(n, 6, 2)]*2+[(n, 6)]*4
    if not n or n % 8 or any(z.shape != shape or not np.isfinite(z).all()
                             for z, shape in zip(args, shapes)):
        raise ValueError("Expected finite arrays with eight cells per preparation")
    args[2] = args[2].copy()
    args[4] = args[4].copy()
    events = np.zeros(len(COUNTERS), np.int64)
    error = backend().guard(n//8, int(check), *args, events)
    if error:
        raise ValueError(f"Invalid daughter geometry or sweep (code {error})")
    if stats is not None:
        for key, count in zip(COUNTERS, events):
            stats[key] = stats.get(key, 0)+int(count)
    return args[2], args[4]


def guard(soma, old, new, d_old, d_goal, angle, caps, *, stats=None):
    """Filter an existing Clear.advance proposal for fixed somata in blocks of 8.

    The primary segments must already have cleared each other and the disks.
    Angles in radians are fixed for a daughter's life. Caps are µm/min over
    five seconds, including displacement of a moving daughter's junction.
    Optional stats accumulates event counts, not counts of distinct branches.
    """
    return _call(soma, old, new, d_old, d_goal, angle, caps, stats, False)


def check_step(soma, old, new, d_old, d_new, angle, caps):
    """Raise if a step fails the same daughter sweep, speed or length checks."""
    _call(soma, old, new, d_old, d_new, angle, caps, None, True)

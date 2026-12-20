"""Paired preactivated-cell sensitivity assay under prescribed tissue gradients.

Use --run for a new batch. Without --run, summarize the saved cell endpoints.
This is an uncoupled screen, with the production spatial sensor and mechanics.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/hierarchy"
sys.path.insert(0, str(ROOT/"group_migration"))
sys.path.insert(0, str(ROOT/"tools"))
from morpho import MorphoCells, MorphoTissueParams, projected_params, simulate_morpho, load_default
from migration_model import tip_speed_params
from receptor_field import ReceptorField
from time_average import Integrated
from tip_screen import _transition

N, GROUPS, REPEATS = 40, 8, 2
DT, T = 5., 10800.
BASE = np.array([.19, 2.745, 2.])
NAMES = ("e12", "eA", "w_rep")
GROUP_CV, CELL_CV = .20, .30


def seeds(group):
    """Independent streams for map, grid jitter, levels of variation and motion."""
    return dict(map_seed=21000+group, grid_seed=31000+group,
                group_seed=41000+group, cell_seed=51000+group)


def multipliers(seed, cv, shape):
    """Positive, unit-expectation factors with the requested coefficient of variation."""
    if not np.isfinite(cv) or cv < 0:
        raise ValueError("Use a nonnegative finite coefficient of variation")
    sigma = np.sqrt(np.log1p(cv**2))
    return np.random.default_rng(seed).lognormal(-.5*sigma**2, sigma, size=shape)


def parameters(group, nested):
    s = seeds(group)
    gm = multipliers(s["group_seed"], GROUP_CV if nested else 0., 3)
    cm = multipliers(s["cell_seed"], CELL_CV if nested else 0., (N, 3))
    return BASE*gm, BASE*gm*cm


def condition(values, block):
    # Expression deviations decay toward the ordinary phenotype targets.
    mo = projected_params(init_phen=2, tnf_on=False, w_rep=values[:, 2:3])
    if block:
        mo.eA = (0.,)*3
    mo.init_expr = (values[:, 0], values[:, 1]*int(not block), mo.e4[2])
    return mo


def overlaps(x, tp, obstacles):
    """Penetration in µm for each soma at each step, including both cells in a pair."""
    r = projected_params().R_soma
    depth = r - np.minimum(x, [tp.Lx, tp.Ly]-x).min(axis=-1)
    for cx, cy, size in obstacles:
        depth = np.maximum(depth, r+size-np.hypot(x[..., 0]-cx, x[..., 1]-cy))
    i, j = np.triu_indices(x.shape[1], 1)
    delta = x[:, i]-x[:, j]
    for a, b, d in zip(i, j, (2*r-np.hypot(delta[..., 0], delta[..., 1])).T):
        depth[:, a] = np.maximum(depth[:, a], d)
        depth[:, b] = np.maximum(depth[:, b], d)
    return np.maximum(0., depth)


def grid(tp, obstacles, seed):
    """Production 8 by 5 jitter boxes, rejecting starts with insufficient clearance."""
    rng = np.random.default_rng(seed)
    size = np.array([tp.Lx/8, tp.Ly/5])
    r = projected_params().R_soma
    points = []
    for ij in np.ndindex(8, 5):
        for _ in range(10000):
            x, y = size*(np.array(ij)+.5+rng.uniform(-.35, .35, 2))
            if all(np.hypot(x-cx, y-cy) > rad+r for cx, cy, rad in obstacles):
                points.append([x, y])
                break
        else:
            raise RuntimeError("Unable to place a soma in its jitter box")
    x = np.array(points)
    assert not overlaps(x[None], tp, obstacles).any()
    return x


class Prescribed(ReceptorField):
    """Form the background field once without cell-bound CD39 or cell release."""
    def __init__(self, tp):
        super().__init__(tp, None)
        super().step(0., 120., np.empty((0, 2)), np.empty(0), np.empty((0, 2)), np.empty(0))

    def sample_all(self, pts, w_atp):
        x = pts.reshape(N, 7, 2)
        self.length = np.linalg.norm(x[:, 1:]-x[:, :1], axis=2)
        return super().sample_all(pts, w_atp)

    def step(self, *args):
        pass


# The existing screen kernel's advance() handles a single cell. Only its
# signaling step is used. Give it the actual receptor levels and phenotype.
WRAPPER = r"""
#include "sensitivity_kernels.c"
API int wall_advance(int n, const Params *params, const double *tab, const double *tab12,
                     const double *weights, double *states, const double *lengths,
                     const double *atp, const double *adp, const double *ado, const double *levels) {
    for(int i=0;i<n;i++) {
        Cell c={0};
        c.e12=levels[4*i]; c.eA=levels[4*i+1]; c.e4=levels[4*i+2];
        c.ph=(int)levels[4*i+3];
        Input in[C]={0};
        for(int j=0;j<K;j++) c.ell[j]=lengths[K*i+j];
        for(int j=0;j<C;j++){
            in[j].a=atp[C*i+j]; in[j].b=adp[C*i+j]; in[j].n=ado[C*i+j];
        }
        for(int j=0;j<88;j++) c.y[j]=states[88*i+j];
        advance(&c,params,tab,tab12,weights,in,0.);
        for(int j=0;j<88;j++){
            if(!isfinite(c.y[j])) return 1;
            states[88*i+j]=c.y[j];
        }
    }
    return 0;
}
"""


def build(directory):
    """Build in a disposable directory outside the repository."""
    folder = Path(directory)
    local = Path(os.getenv("LOCALAPPDATA", "."))/"MicrogliaModels/validation-build"
    compiler = os.getenv("CC") or shutil.which("cc") or str(local/"ziglang/zig.exe")
    cmd = [compiler]
    env = os.environ.copy()
    if Path(compiler).stem == "zig":
        cmd.append("cc")
        env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(local/"cache"))
    lib = folder/("wall.dll" if os.name == "nt" else "wall.so")
    (folder/"wall.c").write_text(WRAPPER, encoding="utf8")
    subprocess.run(cmd+["-std=c99", "-O3", "-fPIC", "-shared", "-I", str(ROOT/"tools"),
                        "-o", str(lib), "wall.c", "-lm"], cwd=folder, env=env, check=True)
    return lib


@lru_cache(None)
def tables(lib):
    advance = ct.CDLL(str(lib)).wall_advance
    advance.argtypes = [ct.c_int]+[np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")]*10
    advance.restype = ct.c_int
    mp = tip_speed_params()
    mo = projected_params()
    c = load_default(mp)
    mc = MorphoCells(c, mo)
    dose = np.r_[0., np.logspace(-12., 3., 2047)]
    tab = np.hstack([_transition(ch, dose, .5).reshape(len(dose), -1) for ch in (c.m4,c.m7,c.my)])
    mat = _transition(c.m12, dose, .5)
    weights = np.r_[mc.w4, mc.w7, mc.g7, c.J_pmleak]
    assert len(weights) == 35 and mc.Ns == 88 and tab.shape == (2048,260)
    # Only fields used by advance() in sensitivity_kernels.c are populated.
    params = np.zeros(27)
    params[:7] = (mp.sensing_power, mp.sensing_half, mp.expression_power, mp.koff,
                  mp.des, mp.kGi, mp.k_pi3k)
    params[20] = mo.K_A2A
    return advance, params, tab, mat, weights


def solver(field, lib):
    fast, *arrays = tables(lib)
    def advance(mc, Y, dt, args, jac_sp, *, fast_jacobian):
        _, a, b, ado, e12, ea, e4, tnfr, loc = args
        assert dt == 5. and not tnfr.any() and not mc.mo.tnf_on
        # The three phenotypes have distinct soma localization multipliers.
        phen = np.argmin(abs(loc[:, :1]-mc.loc_weights(np.arange(3))[:, 0]), axis=1)
        levels = np.column_stack((e12, ea, e4, phen))
        out = Y.copy()
        if fast(N, *arrays, out, field.length, a, b, ado, levels):
            raise FloatingPointError("Nonfinite signaling state")
        return out
    return patch.object(MorphoCells, "advance", advance)


def run_arm(field, start, values, seed, block, lib, duration=T):
    mo = condition(values, block)
    mp = tip_speed_params()
    field.sensor = Integrated(mp, mo, seed, tau=30.)
    with solver(field, lib) if lib else nullcontext():
        d = simulate_morpho(n_cells=N, T=duration, dt=DT, seed=seed, tp=field.tp, mp=mp,
                            mo=mo, initial_soma=start, field=field, save_every=DT,
                            field_every=duration, fast_jacobian=True)
    np.testing.assert_array_equal(d["t"], np.arange(0., duration+DT, DT))
    np.testing.assert_array_equal(d["soma"][0], start)
    np.testing.assert_array_equal(d["e12"][0], values[:, 0])
    np.testing.assert_array_equal(d["eA"][0], values[:, 1]*int(not block))
    assert np.isfinite(d["soma"]).all() and (not block or not d["eA"].any())
    return d


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def simulate_group(args):
    group, lib, destination = args
    t0 = time.monotonic()
    s = seeds(group)
    field = Prescribed(MorphoTissueParams(seed_tissue=s["map_seed"]))
    start = grid(field.tp, field.obst, s["grid_seed"])
    rows, checks = [], []
    for nested in (False, True):
        shared, values = parameters(group, nested)
        for rep in range(REPEATS):
            seed = 61000+group*10+rep
            parts = {}
            for block, name in ((False,"intact"), (True,"block")):
                d = run_arm(field, start, values, seed, block, lib)
                x = d["soma"]
                if group == 0 and nested and rep == 0:
                    ref = run_arm(field, start, values, seed, block, None, 120.)
                    for key in ("soma", "Ptip", "cAMPfold", "Ca", "CIvec"):
                        error = np.abs(d[key][:len(ref["t"])]-ref[key])
                        checks.append(dict(arm=name, seconds=120, key=key, mae=error.mean(),
                                           max_abs=error.max()))
                depth = overlaps(x, field.tp, field.obst)
                parts[name] = dict(dx_um=x[-1, :, 0]-start[:, 0],
                                   dx_1h_um=x[int(3600/DT), :, 0]-start[:, 0],
                                   bad_frames=(depth > 1e-6).sum(axis=0),
                                   max_penetration_um=depth.max(axis=0))
                del d, x
            for i in range(N):
                row = dict(group=group, model="nested" if nested else "homogeneous",
                           repeat=rep, cell=i, **s, motion_seed=seed,
                           x0_um=start[i,0], y0_um=start[i,1])
                row.update(zip(("group_"+k for k in NAMES), shared))
                row.update(zip(NAMES, values[i]))
                for name, metrics in parts.items():
                    row.update({name+"_"+key:v[i] for key,v in metrics.items()})
                rows.append(row)
            print("Group", group, "nested", nested, "repeat", rep,
                  round(time.monotonic()-t0, 1), "seconds", flush=True)
    if checks:
        write_csv(destination/"wall_bdf.csv", checks)
    write_csv(destination/f"wall_cells_{group:02}.csv", rows)


def batch(dest, workers, groups):
    with tempfile.TemporaryDirectory() as tmp:
        lib = build(tmp)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(simulate_group, [(g, lib, dest) for g in range(groups)]))


def load_group(dest, group):
    """Verify the complete blocked design before pairing cells across conditions."""
    with (dest/f"wall_cells_{group:02}.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    result = {}
    identifiers = [(r,i) for r in range(REPEATS) for i in range(N)]
    for name in ("homogeneous", "nested"):
        subset = [row for row in rows if row["model"] == name]
        assert [(int(r["repeat"]), int(r["cell"])) for r in subset] == identifiers
        values = {k:np.array([float(row[k]) for row in subset]).reshape(REPEATS,N)
                  for k in subset[0] if k != "model"}
        for k, v in dict(group=group, **seeds(group)).items():
            assert (values[k] == v).all()
        assert (values["motion_seed"] == 61000+10*group+np.arange(REPEATS)[:,None]).all()
        shared, truth = parameters(group, name == "nested")
        for j, k in enumerate(NAMES):
            np.testing.assert_allclose(values["group_"+k], shared[j], rtol=1e-12)
            np.testing.assert_allclose(values[k], np.tile(truth[:,j], (REPEATS,1)), rtol=1e-12)
        assert all(np.isfinite(a).all() for a in values.values())
        result[name] = values
    assert len(rows) == 2*N*REPEATS
    for key in ("x0_um", "y0_um"):
        x = result["homogeneous"][key][0]
        assert all((r[key] == x).all() for r in result.values())
    return result


def common_clean(group):
    """Retain cell identities with no penetration >1e-6 µm in any paired trajectory."""
    return ~np.logical_or.reduce([values[arm+"_bad_frames"].any(axis=0)
                                  for values in group.values() for arm in ("intact","block")])


def cohorts(data):
    x = data["nested"]["x0_um"][0]
    return {"all":np.ones(N,bool), "near":x < 100, "middle":(x >= 100) & (x < 250),
            "far":x >= 250, "always_clear":common_clean(data)}


def score(intact, block):
    """Input arrays [motion repeat, matched cell]. Positive dx means away."""
    if (intact.shape != block.shape or intact.ndim != 2 or intact.shape[0] != 2
            or not intact.shape[1] or not (np.isfinite(intact).all() and np.isfinite(block).all())):
        raise ValueError("Expected two paired motion histories for at least one cell")
    a, b = intact.mean(1), block.mean(1)
    away = intact > 0
    reversal = away & (block < 0)
    return dict(cells=intact.shape[1], episodes=intact.size,
                intact_um=a.mean(), block_um=b.mean(), difference_um=(a-b).mean(),
                intact_away=away.mean(), block_away=(block > 0).mean(),
                cell_reversal=reversal.mean(), intact_away_both=away.all(axis=0).mean(),
                cell_reversal_both=reversal.all(axis=0).mean(),
                intact_sign_change=(away[0] != away[1]).mean(),
                intact_repeat1_um=a[0], intact_repeat2_um=a[1],
                block_repeat1_um=b[0], block_repeat2_um=b[1],
                group_reversal=int(a.mean() > 0 > b.mean()),
                group_majority=int(away.mean() > .5),
                repeats_reversed=int(((a>0) & (b<0)).sum()),
                repeat_majorities=int((away.mean(axis=1) > .5).sum()))


def bootstrap(x):
    """Percentile intervals from whole-layout resampling, preserving all pairing."""
    x = np.asarray(x, dtype=float)
    draws = np.random.default_rng(71000).integers(len(x), size=(20000, len(x)))
    lo, hi = np.quantile(x[draws].mean(axis=1), [.025,.975])
    return dict(mean=x.mean(), sd=x.std(ddof=1), minimum=x.min(), maximum=x.max(),
                lower95=lo, upper95=hi)


def variation(x):
    """Exact variance identity for a balanced [layout, repeat, cell] panel.

    These are empirical population moments. Cell differences include position
    and finite-repeat variation. They are not biological variance components.
    """
    means = x.mean(axis=1)
    v = np.array([means.mean(axis=1).var(), means.var(axis=1).mean(),
                  x.var(axis=1).mean()])
    np.testing.assert_allclose(v.sum(), x.var(), atol=1e-10)
    fractions = v/v.sum() if v.sum() else np.full(3,np.nan)
    return dict(total_sd=x.std(), layout_sd=np.sqrt(v[0]), cell_within_layout_sd=np.sqrt(v[1]),
                repeat_within_cell_sd=np.sqrt(v[2]), layout_var_fraction=fractions[0],
                cell_var_fraction=fractions[1], repeat_var_fraction=fractions[2])


def plot(dest, rows):
    """One line and one bar per independent layout in the nested condition."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panel = [r for r in rows if r["hours"] == 3 and r["model"] == "nested" and r["cohort"] == "all"]
    y = np.array([r["group"] for r in panel])
    v = lambda key: np.array([r[key] for r in panel])
    fig, (left, right) = plt.subplots(1,2, figsize=(10,4.45), sharey=True, layout="constrained")
    for ax in (left, right):
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e7ea", lw=.7)
        ax.tick_params(axis="y", length=0)
        ax.set_yticks(y)
        ax.set_ylim(y[-1]+.6, y[0]-.6)
    left.axvline(0, color="#56616b", lw=.9)
    left.hlines(y, v("block_um"), v("intact_um"), color="#adbdc8", lw=1.8)
    for arm, label, color in (("block", "A2A blocked", "#3d68a0"), ("intact", "A2A intact", "#b14b25")):
        left.scatter(v(arm+"_um"), y, color=color, label=label, s=43, zorder=3)
    left.set_title("A   Group movement", loc="left", weight="bold", pad=10)
    left.set_xlabel("Mean change in distance from wall at 3 h (µm)")
    left.set_ylabel("Layout")
    left.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,-.22), ncol=2)
    both = v("cell_reversal_both")
    once = 2*(v("cell_reversal")-both)
    right.set_title("B   Cells reversing with A2A blockade", loc="left", weight="bold", pad=10)
    offset = np.zeros(len(panel))
    for fraction, label, color in ((both,"Both repeats","#006c6d"), (once,"One repeat","#77c3b9"),
                                   (1.-both-once,"Neither","#dce4eb")):
        right.barh(y, fraction*100, left=offset*100, height=.64, color=color, label=label)
        offset += fraction
    right.set_xlim(0,100)
    right.set_xlabel("Share of cells in each layout (%)")
    right.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,-.22), ncol=3,
                 handlelength=1, columnspacing=1)
    fig.savefig(dest/"wall.png", dpi=190)
    plt.close(fig)


def summarize(dest, groups):
    rows, spreads = [], []
    layouts = [load_group(dest, group) for group in range(groups)]
    for name in ("homogeneous", "nested"):
        a,b = [np.stack([d[name][arm+"_dx_um"] for d in layouts]) for arm in ("intact", "block")]
        for label, x in (("intact",a), ("block",b), ("difference",a-b)):
            spreads.append(dict(model=name, metric=label+"_um", **variation(x)))
    write_csv(dest/"wall_variation.csv", spreads)
    for group, data in enumerate(layouts):
        for name, v in data.items():
            depth = np.stack([v[k+"_max_penetration_um"] for k in ("intact","block")])
            assert (depth >= 0.).all()
            for cohort, keep in cohorts(data).items():
                for hours, key in ((1, "_dx_1h_um"), (3, "_dx_um")):
                    a, b = (v[k+key][:,keep] for k in ("intact", "block"))
                    rows.append(dict(group=group, model=name, cohort=cohort, hours=hours,
                                     max_3h_penetration_um=depth[:,:,keep].max(),
                                     **score(a,b)))
    write_csv(dest/"wall_groups.csv", rows)
    plot(dest, rows)
    summary = []
    metrics = ("intact_um", "block_um", "difference_um", "intact_away", "block_away",
               "cell_reversal", "intact_away_both", "cell_reversal_both", "intact_sign_change")
    for hours in (1, 3):
        for cohort in cohorts(layouts[0]):
            panel = [r for r in rows if r["hours"] == hours and r["cohort"] == cohort]
            baseline = {}
            for name in ("homogeneous", "nested"):
                subset = [r for r in panel if r["model"] == name]
                print(hours, "h", cohort, name, "matched cells", sum(r["cells"] for r in subset),
                      "layouts reversed", sum(r["group_reversal"] for r in subset), "/", groups,
                      "repeats reversed", sum(r["repeats_reversed"] for r in subset), "/", groups*2,
                      "majority away", sum(r["group_majority"] for r in subset), "/", groups)
                for metric in metrics:
                    x = np.array([r[metric] for r in subset])
                    meta = dict(hours=hours, cohort=cohort, metric=metric, groups=groups)
                    summary.append(dict(model=name, **meta, **bootstrap(x)))
                    if name == "homogeneous":
                        baseline[metric] = x
                    else:
                        summary.append(dict(model="nested_minus_homogeneous", **meta,
                                            **bootstrap(x-baseline[metric])))
    write_csv(dest/"wall_summary.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--groups", type=int, default=GROUPS)
    p.add_argument("--dest", type=Path, default=OUT)
    args = p.parse_args()
    if not 2 <= args.groups <= 100 or args.workers < 1:
        p.error("Choose 2–100 layouts and at least one worker")
    if args.run:
        batch(args.dest, args.workers, args.groups)
    summarize(args.dest, args.groups)

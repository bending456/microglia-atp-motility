"""Paired P2Y12 kinetic sensitivity for preactivated cells in live tissue.

Run with --run to generate the archives. The default only reads and scores
them. Uses the same accelerated signaling kernel as hierarchy_wall.py.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import csv
from functools import lru_cache
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import hierarchy_wall as h
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from migration_model import build_p2y12
from turnover_rates import params as kinetics

OUT = h.ROOT / "results/turnover"
GROUPS, FAST_GROUPS = 4, 2
KINETICS = ("reference", "adapted", "fast")


def matrix(name):
    """The C step reads this matrix for all P2Y12 rates, including reverse rates."""
    grid = np.r_[0., np.logspace(-12., 3., 2047)]
    return h._transition(build_p2y12(kinetics(name)), grid, .5)


@lru_cache(None)
def tables(lib, name):
    advance, params, tab, original, weights = h.tables(lib)
    mp = kinetics(name)
    params = params.copy()
    params[3:5] = mp.koff, mp.des
    mat = matrix(name)
    if name == "reference":
        np.testing.assert_array_equal(mat, original)
    else:
        assert not np.array_equal(mat, original)
    return advance, params, tab, mat, weights


def solver(field, lib, name):
    # The existing wall wrapper binds the supplied tables when constructing
    # the context. Restore its ordinary table provider before the run.
    with patch.object(h, "tables", return_value=tables(lib, name)):
        return h.solver(field, lib)


class LiveField(h.ReceptorField):
    """Keep the production step. Factor the same sparse system in a cheaper order."""
    def _factor(self, L, fixed):
        free = sp.diags((~fixed).astype(float))
        m = sp.eye(L.shape[0], format="csc") - self.tp.dt_field*(free @ L)
        return splu(m.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                    options={"SymmetricMode": True}).solve

    def __init__(self, tp, sensor):
        super().__init__(tp, sensor)
        self.atp = []
        # TNF transcription is off and the initial TNF field is zero.
        self.solveT = self.no_tnf

    @staticmethod
    def no_tnf(rhs):
        if rhs.any():
            raise ValueError("The accelerated wall run requires zero TNF release")
        return rhs

    def sample_all(self, pts, w_atp):
        x = pts.reshape(h.N, 7, 2)
        self.length = np.linalg.norm(x[:, 1:]-x[:, :1], axis=2)
        result = super().sample_all(pts, w_atp)
        self.atp.append(result["A"][::7].copy())
        return result


def arm(group, name, block, lib=None, duration=h.T):
    """Fresh zero fields per arm. None selects BDF with ordinary field solves."""
    s = h.seeds(group)
    tp = h.MorphoTissueParams(seed_tissue=s["map_seed"])
    mo = h.projected_params(init_phen=2, tnf_on=False, w_rep=2.)
    if block:
        mo.eA = (0.,)*3
    mp = kinetics(name)
    seed = 61000+10*group
    sensor = h.Integrated(mp, mo, seed, tau=30.)
    cls = LiveField if lib else h.ReceptorField
    field = cls(tp, sensor)
    start = h.grid(tp, field.obst, s["grid_seed"])
    with solver(field, lib, name) if lib else nullcontext():
        d = h.simulate_morpho(n_cells=h.N, T=duration, dt=h.DT, tp=tp, mp=mp, mo=mo,
                              seed=seed, field=field, initial_soma=start,
                              save_every=h.DT, field_every=duration, fast_jacobian=True)
    np.testing.assert_array_equal(d["soma"][0], start)
    np.testing.assert_array_equal(d["t"], np.arange(0., duration+h.DT, h.DT))
    assert not d["TNF_soma"].any() and not d["Qtnf"].any() and not d["Q"].any()
    assert not block or not d["eA"].any()
    if lib:
        d["ATP_soma"] = np.array(field.atp)
    return d


def archive(dest, group, name, block):
    return dest / f"wall_{name}_{group:02}_{'block' if block else 'intact'}.npz"


def simulate(args):
    group, name, block, lib, dest = args
    start = time.monotonic()
    path = archive(dest, group, name, block)
    d = arm(group, name, block, lib)
    bad = h.overlaps(d["soma"], h.MorphoTissueParams(), d["obst"])
    values = {k:d[k] for k in ("t","soma","phen","obst","ATP_soma","ADP_soma","Ado_soma")}
    assert all(np.isfinite(a).all() for a in values.values())
    if group == 0:
        checks = []
        ref = arm(group, name, block, duration=120.)
        for k in ("soma","CIvec","Ptip","cAMPfold","Ca","ADP_soma","Ado_soma"):
            error = np.abs(d[k][:len(ref["t"])]-ref[k])
            checks.append(dict(preset=name, block=int(block), seconds=120, key=k,
                               mae=error.mean(), max_abs=error.max()))
        h.write_csv(path.with_suffix(".csv"), checks)
    mp = kinetics(name)
    np.savez_compressed(path, **values, group=group, preset=name, block=block,
                        motion_seed=61000+10*group, map_seed=h.seeds(group)["map_seed"],
                        rates=[mp.koff, mp.koff_d, mp.des, mp.des_r],
                        bad_frames=(bad>1e-6).sum(axis=0), max_depth=bad.max(axis=0))
    print(path.name, round(time.monotonic()-start, 1), "seconds", flush=True)


def design(groups=GROUPS, fast=FAST_GROUPS):
    return [(g,name,block) for name in KINETICS
            for g in range(fast if name == "fast" else groups) for block in (False,True)]


def batch(dest, workers, jobs):
    dest.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        lib = h.build(tmp)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(simulate, [(*job,lib,dest) for job in jobs]))


def read_arm(dest, group, name, block):
    """Check production times, kinetic identity, geometry and concentration data."""
    s = h.seeds(group)
    mp = kinetics(name)
    path = archive(dest, group, name, block)
    with np.load(path, allow_pickle=False) as z:
        d = {key:z[key] for key in z.files}
    assert (str(d["preset"]), int(d["group"]), bool(d["block"])) == (name, group, block)
    assert int(d["map_seed"]) == s["map_seed"] and int(d["motion_seed"]) == 61000+10*group
    np.testing.assert_array_equal(d["rates"], [mp.koff, mp.koff_d, mp.des, mp.des_r])
    np.testing.assert_array_equal(d["t"], np.arange(0., h.T+h.DT, h.DT))
    shape = len(d["t"]), h.N
    assert d["soma"].shape == shape+(2,) and np.isfinite(d["soma"]).all()
    assert d["phen"].shape == shape and np.isin(d["phen"], [0,1,2]).all()
    assert (d["phen"][0] == 2).all()
    tp = h.MorphoTissueParams(seed_tissue=s["map_seed"])
    np.testing.assert_allclose(d["soma"][0], h.grid(tp,d["obst"],s["grid_seed"]), atol=1e-10, rtol=0.)
    depth = h.overlaps(d["soma"], tp, d["obst"])
    np.testing.assert_array_equal(d["bad_frames"], (depth>1e-6).sum(axis=0))
    np.testing.assert_allclose(d["max_depth"], depth.max(axis=0), atol=1e-10)
    for key in ("ATP_soma", "ADP_soma", "Ado_soma"):
        a = d[key]
        assert a.shape == shape and np.isfinite(a).all() and a.min() >= 0
        assert not a[0].any() and a[1:].max() > 0
    return d


def chemistry(d):
    """Describe all 5 s soma observations. Avoid ratios in nearly empty tissue."""
    a, b, n = (d[k+"_soma"] for k in ("ATP","ADP","Ado"))
    mask = a >= .01
    p10, median, p90 = np.quantile(b[mask]/a[mask], [.10,.50,.90])
    return dict(ATP_uM=a.mean(), ADP_uM=b.mean(), Ado_uM=n.mean(),
                observations=a.size, ATP_ge_10nM=mask.sum(),
                ratio_p10=p10, ratio_median=median, ratio_p90=p90)


def measures(intact, block, keep):
    """Positive change in x denotes motion away from the ATP source wall."""
    x, y = intact["soma"][:,keep,0], block["soma"][:,keep,0]
    np.testing.assert_array_equal(x[0], y[0])
    if not keep.any():
        raise ValueError("No matched trajectories")
    a, b = x[-1]-x[0], y[-1]-y[0]
    return dict(cells=len(a), intact_um=a.mean(), block_um=b.mean(), difference_um=(a-b).mean(),
                intact_away=(a>0).sum(), block_away=(b>0).sum(),
                intact_fraction=(a>0).mean(), block_fraction=(b>0).mean(),
                reversed_cells=((a>0)&(b<0)).sum(), reversal=int(a.mean()>0>b.mean()),
                majority=int((a>0).mean()>.5))


def plot(dest, rows):
    """Show each paired layout to make the size of the fast subset visible."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panel = [r for name in KINETICS for r in rows if r["cohort"] == "all" and r["preset"] == name]
    y = np.arange(len(panel))
    names = [f'{r["preset"].capitalize()}   {r["group"]}' for r in panel]
    fig,axes = plt.subplots(1,2, figsize=(9., 2.0+.31*len(y)), sharey=True, layout="constrained")
    for ax,metric,scale,title,xlabel,anchor in zip(
        axes, ("um","fraction"), (1,100), ("A   Mean movement","B   Cells moving away"),
        ("Change in wall distance at 3 h (µm)","Share of 40 cells at 3 h (%)"), (0,50)
    ):
        a,b = [np.array([r[arm+"_"+metric] for r in panel])*scale for arm in ("intact","block")]
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e7ea", lw=.8)
        ax.axvline(anchor,color="#4d626f", lw=.9, ls="--")
        ax.hlines(y,b,a,color="#b5c2cc",lw=2)
        for j in y[1:]:
            if panel[j]["preset"] != panel[j-1]["preset"]:
                ax.axhline(j-.5, color="#d8e0e5", lw=1)
        ax.scatter(b,y,label="A2A blocked",color="#3d68a0",marker="s",s=34,zorder=3)
        ax.scatter(a,y,label="A2A intact",color="#b14b25",s=40,zorder=3)
        ax.set_ylim(len(y)-.4,-.6)
        ax.set_yticks(y, names)
        ax.set_title(title,loc="left",weight="bold",pad=10)
        ax.set_xlabel(xlabel)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    axes[0].set_ylabel("Preset and layout")
    axes[1].set_xlim(0,100)
    axes[0].legend(loc="upper center",bbox_to_anchor=(1,-.16),ncol=2,frameon=False)
    fig.savefig(dest/"wall.png", dpi=190)
    plt.close(fig)


def summarize(dest, jobs):
    """Give every map the same weight and compare each preset to its paired reference."""
    results, rows, chem, checks = [], [], [], []
    for group in sorted({j[0] for j in jobs}):
        names = [n for n in KINETICS if (group,n,False) in jobs]
        arms = {}
        for n in names:
            for b in (False, True):
                d = arms[n,b] = read_arm(dest, group, n, b)
                ref = arms["reference",False]
                np.testing.assert_array_equal(d["soma"][0], ref["soma"][0])
                np.testing.assert_array_equal(d["obst"], ref["obst"])
                chem.append(dict(group=group, preset=n, block=int(b), **chemistry(d),
                                 bad_frames=d["bad_frames"].sum(), worst_um=d["max_depth"].max()))
                if group == 0:
                    with archive(dest, group, n, b).with_suffix(".csv").open(encoding="utf8") as f:
                        chk = list(csv.DictReader(f))
                    assert len(chk)==7 and all(r["preset"]==n and int(r["block"])==b
                                                and int(r["seconds"])==120 for r in chk)
                    checks.extend(chk)
        x = ref["soma"][0,:,0]
        # Selection after motion is biased. Use only for sensitivity, with the
        # same cells in all four reference/adapted arms regardless of fast runs.
        clear = np.logical_and.reduce([d["bad_frames"]==0 for (n,b), d in arms.items() if n != "fast"])
        masks = {"all":np.ones_like(x,bool), "near":x<100., "middle":(x>=100.)&(x<250.),
                 "far":x>=250., "clear_primary":clear}
        for cohort, keep in masks.items():
            base = measures(arms["reference",False], arms["reference",True], keep)
            for name in names:
                if cohort == "clear_primary" and name == "fast":
                    continue
                m = measures(arms[name,False], arms[name,True], keep)
                shifts = {"shift_"+k:m[k]-base[k] for k in ("intact_um","block_um","difference_um")}
                rows.append(dict(group=group, preset=name, cohort=cohort, **m, **shifts))
    for name in KINETICS:
        for cohort in masks:
            sub = [r for r in rows if r["preset"] == name and r["cohort"] == cohort]
            if not sub:
                continue
            row = dict(preset=name, cohort=cohort, layouts=len(sub))
            for key in ("cells","intact_away","block_away","reversed_cells","reversal","majority"):
                row[key] = sum(r[key] for r in sub)
            for key in ("intact_um","block_um","difference_um","intact_fraction","block_fraction",
                        "shift_intact_um","shift_block_um","shift_difference_um"):
                a = np.array([r[key] for r in sub])
                row[key] = a.mean()
                row["sd_"+key] = a.std(ddof=1) if len(a)>1 else ""
            results.append(row)
            if cohort == "all":
                print(row)
    h.write_csv(dest/"wall_layouts.csv", rows)
    h.write_csv(dest/"wall_summary.csv", results)
    h.write_csv(dest/"wall_chemistry.csv", chem)
    h.write_csv(dest/"wall_bdf.csv", checks)
    plot(dest, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--dest",type=Path,default=OUT)
    parser.add_argument("--groups",type=int,default=GROUPS)
    parser.add_argument("--fast-groups",type=int,default=FAST_GROUPS)
    args = parser.parse_args()
    if not 0 <= args.fast_groups <= args.groups or args.groups < 2:
        parser.error("Use at least two layouts and a subset for the fast condition")
    jobs = design(args.groups,args.fast_groups)
    if args.run:
        batch(args.dest,args.workers,jobs)
    summarize(args.dest,jobs)

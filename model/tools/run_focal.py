"""Convergence of six moving processes per fixed surveillant soma in 2D.

Eight somata sit on a circle of radius 40 µm for 30 min. Each run uses
the morphology model's signalling, length limits, steering and noise.
Phenotype transitions, ATP release, TNF, adenosine and obstacles are off.
At r >= 1 µm from the centre, ATP = 100 exp(-(r-1)/200)/r µM, ADP =
0.30 ATP. Inside, both concentrations stay at their edge values. The
P2Y12 agonist gradient is the analytic gradient of ADP + atp_rel ATP.
This imposed field stays fixed. A uniform control matches both nucleotide
concentrations at the somata, with the same virtual centre for scoring.

Compare local (v0.4.1), competitive, competitive with P2Y12 knocked out,
and competitive in the uniform bath using paired seeds 1, 2 and 3. At
each 5 s sample, measure the minimum centre-to-tip distance for each cell.
Count each cell once per radius (inclusive 2 or 10 µm). "Ever" includes
t=0, "peak" is the largest simultaneous count within one run, and "end"
is the simultaneous count at 30 min. Tips can leave again. Distances
between frames and intersections of process shafts are not scored.

Run from the repository root with python tools/run_focal.py. Supply
--replot to regenerate the summary and figures from focal_traces.npz.
Use --no-steering to repeat the two focal conditions with kappa_phi = 0.
This removes direct steering by the field without suppressing extension.
"""
import argparse
import csv
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "sensing" / "focal"
sys.path.insert(0, str(ROOT / "group_migration"))
from morpho import MigParams, MorphParams, MorphoTissueParams, simulate_morpho

SEEDS = (1, 2, 3)
CASES = ("local", "competitive", "P2Y12_KO", "uniform")
LABELS = ("Local", "Competitive", "P2Y12 KO", "Uniform bath")
COLORS = ("#526678", "#007873", "#7451A8", "#BB581F")
DT, DURATION = 5., 1800.
N_CELLS, RING = 8, 40.
SOURCE, RADIUS, DECAY, ADP_RATIO = 100., 1., 200., .30
TISSUE = MorphoTissueParams(Lx=240., Ly=240., A_src=SOURCE, n_obst=0, Q_max=0.)
CENTER = np.array([TISSUE.Lx, TISSUE.Ly]) / 2
ANGLES = np.arange(N_CELLS) * 2 * np.pi / N_CELLS
SOMA = CENTER + RING * np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def atp(r):
    d = np.maximum(r, RADIUS)
    return SOURCE * (RADIUS / d) * np.exp(-(d - RADIUS) / DECAY)


class FocalField:
    """Static bath. Grid arrays serve only the tissue snapshot interface."""

    def __init__(self, uniform=False):
        self.uniform = uniform
        self.obst = []
        self.x = np.arange(0, TISSUE.Lx + TISSUE.dx, TISSUE.dx)
        self.y = np.arange(0, TISSUE.Ly + TISSUE.dx, TISSUE.dx)
        r = np.hypot(self.x[:, None] - CENTER[0], self.y[None, :] - CENTER[1])
        self.A = np.full_like(r, atp(RING)) if uniform else atp(r)
        self.B = ADP_RATIO * self.A
        self.N = self.T = self.D = np.zeros_like(r)

    def sample_all(self, pts, w_atp):
        inward = CENTER - pts
        r = np.linalg.norm(inward, axis=1)
        zero = np.zeros_like(r)
        if self.uniform:
            a = np.full_like(r, atp(RING))
            gx = gy = zero
        else:
            a = atp(r)
            d = np.maximum(r, RADIUS)
            slope = (ADP_RATIO + w_atp) * a * (1 / d + 1 / DECAY)
            scale = np.where(r > RADIUS, slope / d, 0.)
            gx, gy = (inward * scale[:, None]).T
        return dict(A=a, B=ADP_RATIO*a, N=zero, T=zero, gx=gx, gy=gy, nx=zero, ny=zero)

    def step(self, *args):
        pass  # Clamped at the analytic profile throughout the experiment.


def simulate(case, seed, duration, no_steering=False, *, calibrated=False):
    weight = 0. if case == "P2Y12_KO" else 1.
    if calibrated:
        from migration_model import calibrated_params
        mp = calibrated_params(w_p2y12=weight)
    else:
        mp = MigParams(sensing="local" if case == "local" else "competitive",
                       w_p2y12=weight)
    mo = MorphParams(allow_transitions=False, tnf_on=False)
    if no_steering:
        mo.kappa_phi = 0.
    result = simulate_morpho(n_cells=N_CELLS, T=duration, dt=DT, seed=seed, mp=mp,
                             tp=TISSUE, mo=mo, save_every=DT, field_every=duration,
                             field=FocalField(case == "uniform"), initial_soma=SOMA,
                             fast_jacobian=calibrated)
    np.testing.assert_array_equal(result["t"], np.arange(0, duration + DT, DT))
    np.testing.assert_array_equal(result["soma"], np.broadcast_to(SOMA, result["soma"].shape))
    if (result["phen"].any() or result["Q"].any() or result["TNF_soma"].any()
            or not np.isfinite(result["tips"]).all()
            or np.max(result["ell"]) > mo.ell_max[0] + 1e-8):
        raise ValueError(f"Invalid focal simulation: {case}, seed {seed}")
    return result["tips"]


def run(path, duration=DURATION, no_steering=False):
    """Store traces with axes case, seed, time, cell, process, xy as applicable."""
    tips = []
    cases = CASES[:2] if no_steering else CASES
    for case in cases:
        paired = []
        for seed in SEEDS:
            print(f"Running {case}, seed {seed}", flush=True)
            paired.append(simulate(case, seed, duration, no_steering))
        tips.append(paired)
    tips = np.array(tips)
    np.testing.assert_array_equal(tips[:, :, 0], np.broadcast_to(tips[0, :, 0], tips[:, :, 0].shape))
    distances = np.linalg.norm(tips - CENTER, axis=-1)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, cases=cases, seeds=SEEDS, t_s=np.arange(0, duration + DT, DT),
                        center_um=CENTER, soma_um=SOMA, tips_um=tips,
                        nearest_um=distances.min(axis=-1),
                        nearest_tip_index=distances.argmin(axis=-1).astype(np.uint8))
    tmp.replace(path)


def summarize(data, out, prefix="focal"):
    t = data["t_s"]
    rows = []
    for case, runs in zip(data["cases"], data["nearest_um"]):
        for seed, nearest in zip(data["seeds"], runs):
            mean = nearest.mean(axis=1)
            row = dict(case=case, seed=seed, cells=nearest.shape[1], duration_s=t[-1],
                       mean_nearest_start_um=mean[0], mean_nearest_min_um=mean.min(),
                       time_min_s=t[mean.argmin()], mean_nearest_max_um=mean.max(),
                       mean_nearest_end_um=mean[-1])
            late = t > max(0., t[-1] - 600)
            row["mean_nearest_last10min_um"] = mean[late].mean()
            for radius in (2, 10):
                hit = nearest <= radius
                count = hit.sum(axis=1)
                row.update({f"start_{radius}um": count[0],
                            f"ever_{radius}um": hit.any(axis=0).sum(),
                            f"peak_{radius}um": count.max(),
                            f"first_peak_{radius}um_s": t[count.argmax()] if count.max() else "",
                            f"end_{radius}um": count[-1],
                            f"mean_last10min_{radius}um": count[late].mean()})
            rows.append(row)
    with (out / f"{prefix}_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot(data, out, labels=LABELS, colors=COLORS, caption=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle

    t = data["t_s"] / 60
    nr = data["nearest_um"]  # case, seed, time, cell
    ink, muted = "#142d42", "#475e73"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": muted, "xtick.color": muted,
                         "ytick.color": muted, "axes.edgecolor": "#b8c6d1", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8))
    fig.subplots_adjust(left=.07, right=.975, bottom=.12, top=.81, wspace=.2, hspace=.47)
    fig.text(.07, .944, "Do microglial processes converge on a focal ATP source?",
             size=18, weight="bold")
    fig.text(.07, .9, "Eight fixed cells per run  •  Six tips per cell  •  Mean over three paired seeds  •  Simulated",
             color=muted, size=11)
    series = [
        ("A   Nearest tip per cell", "Mean distance to centre (µm)", nr.mean(axis=-1)),
        ("B   Cells with a tip within 10 µm", "Simultaneous cells", (nr <= 10).sum(axis=-1)),
        ("C   Cells with a tip within 2 µm", "Simultaneous cells", (nr <= 2).sum(axis=-1)),
        ("D   Cells that have reached 2 µm", "Distinct cells so far",
         np.logical_or.accumulate(nr <= 2, axis=2).sum(axis=-1)),
    ]
    for j, (ax, (title, label, values)) in enumerate(zip(axes.flat, series)):
        ax.set_title(title, fontsize=12, loc="left", weight="bold", pad=9)
        for y, color, name, ls in zip(values, colors, labels, ("-", "-", "--", ":")):
            ax.plot(t, y.mean(axis=0), color=color, label=name, ls=ls, lw=1.8,
                    drawstyle="steps-post" if j else "default")
        ax.set(xlim=(0, t[-1]), xlabel="Time (min)", ylabel=label)
        ax.grid(axis="y", color="#e5ebf0")
        if j:
            ax.set(ylim=(-.2, 8.2), yticks=range(0, 9, 2))
        else:
            ax.set_ylim(bottom=0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, loc="upper right",
               bbox_to_anchor=(.98, .888), frameon=False)
    fig.text(.07, .027, caption or "P2Y12 KO and uniform bath use competitive signalling. The bath matches both nucleotides at the somata.",
             color=muted, fontsize=10)
    fig.savefig(out / "focal_convergence.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(14, 5.05))
    fig.subplots_adjust(left=.02, right=.98, top=.79, bottom=.14, wspace=.05)
    fig.text(.025, .923, f"Process geometry after {t[-1]:g} min", weight="bold", size=17)
    fig.text(.025, .855, f"Paired seed {data['seeds'][0]}  •  Grey lines show initial arms. Coloured lines show final arms.",
             color=muted, size=11)
    soma = data["soma_um"] - data["center_um"]
    for ax, tips, name, color in zip(axes, data["tips_um"][:, 0], labels, colors):
        ax.set(aspect="equal", xlim=(-105, 105), ylim=(-105, 105))
        ax.set_title(name, weight="bold", color=color, fontsize=12)
        ax.set_axis_off()
        for snapshot, shade, width in ((tips[0], "#d1dce4", 1.), (tips[-1], color, 1.35)):
            arms = np.stack((np.broadcast_to(soma[:, None, :], snapshot.shape),
                             snapshot - data["center_um"]), axis=-2)
            ax.add_collection(LineCollection(arms.reshape(-1, 2, 2), colors=shade, linewidths=width))
        for xy in soma:
            ax.add_patch(Circle(xy, MorphParams().R_soma, color=color, zorder=3))
        ax.add_patch(Circle((0, 0), 10, fill=False, ec=ink, ls="--", lw=1, zorder=4))
        ax.add_patch(Circle((0, 0), 2, color=ink, zorder=4))
        ax.plot([-95, -75], [-95, -95], lw=2.4, c=ink, solid_capstyle="butt")
        ax.text(-85, -90, "20 µm", ha="center", size=8)
    fig.text(.025, .047, "The central dot and dashed ring mark 2 and 10 µm radii. The uniform bath uses a virtual centre.",
             color=muted)
    fig.savefig(out / "focal_geometry.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--replot", action="store_true")
    parser.add_argument("--no-steering", action="store_true", help="Turn off direct gradient steering")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    prefix = "no_steering" if args.no_steering else "focal"
    path = out / f"{prefix}_traces.npz"
    if not args.replot:
        run(path, no_steering=args.no_steering)
    with np.load(path) as data:
        summarize(data, out, prefix)
        if not args.no_steering:
            plot(data, out)


if __name__ == "__main__":
    main()

"""Recompute same-cell responses and Figure_comparison from four compact tables.

Optional --check-archives verifies the original observations against the larger
development archives. This option needs compare.py but does not write its files.
"""
import argparse
import csv
from itertools import combinations
from math import factorial, prod
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREPS = tuple(range(245, 253))
STAGES = ("Original priority", "Priority removed", "Dynamic membrane", "Local P2Y12",
          "Secondary branching", "Arm calcium", "Vesicles", "Competition", "Transport",
          "Stabilisation and inhibition", "Contact feedback")
SHORT = ("Priority", "Priority removed", "Dynamic membrane", "Local P2Y12",
         "Branching", "Arm calcium", "Vesicles", "Competition", "Transport",
         "Stabilisation + inhibition", "Contact feedback")
SPEED = (STAGES[0], STAGES[-2], STAGES[-1])
DOSES = (1, 3, 10)
YEARS = (2024, 2019)


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(folder, name, records):
    with (folder / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def bootstrap_design():
    """All ordered eight-preparation resamples via 6,435 unique multiplicities."""
    counts = np.array([np.diff((-1, *bars, 15)) - 1
                       for bars in combinations(range(15), 7)], dtype=int)
    mass = np.array([factorial(8) // prod(factorial(int(k)) for k in v)
                     for v in counts], dtype=np.int64)
    assert counts.shape == (6435, 8) and np.all(counts.sum(axis=1) == 8)
    assert mass.sum() == 8**8 and np.all(mass @ counts == 8**8)
    return counts, mass


COUNTS, MASS = bootstrap_design()


def limits(values):
    """Inverse empirical CDF for the exact percentile bootstrap."""
    y = (COUNTS @ values) / 8
    order = y.argsort()
    cumulative = np.cumsum(MASS[order])
    idx = np.searchsorted(cumulative, [8**8 * .025, 8**8 * .975])
    return y[order[idx]]


def observations():
    table = rows("primary_lengths.csv")
    assert len(table) == 11*8*8*6
    shape = (11, 8, 8, 6)
    delta = np.full(shape, np.nan)
    start = np.full(shape, np.nan)
    mask = np.zeros(shape, bool)
    for row in table:
        idx = (STAGES.index(row["stage"]), PREPS.index(int(row["prep"])),
               range(1, 9).index(int(row["cell"])), range(1, 7).index(int(row["primary"])))
        assert np.isnan(delta[idx]), "Duplicate arm"
        start[idx] = float(row["initial_um"])
        delta[idx] = float(row["delta_um"])
        assert abs(float(row["final_um"]) - start[idx] - delta[idx]) < 1e-12
        assert row["initial_orientation"] in ("toward", "away")
        mask[idx] = row["initial_orientation"] == "toward"
    assert np.isfinite(delta).all() and np.all(start == start[0]) and np.all(mask == mask[0])
    assert mask[0].sum() == 197 and np.all(mask.any(-1) & (~mask).any(-1))
    expected = [r for r in rows("orientation_summary.csv") if int(r["minute"]) == 20]
    assert len(expected) == 22
    means = []
    for direction, subset in (("toward", mask), ("away", ~mask)):
        change = (delta*subset).sum(-1) / subset.sum(-1)
        means.append(change)
        for i, stage in enumerate(STAGES):
            ref, = [r for r in expected if r["stage"] == stage and
                    r["initial_orientation"] == direction]
            a = delta[i][subset[i]]
            assert len(a) == int(ref["processes"]) and (a < 0).sum() == int(ref["shortened"])
            assert (a < -2).sum() == int(ref["shortened_gt2"])
            np.testing.assert_allclose([a.mean(), change[i].mean()],
                [float(ref["mean_arm_um"]), float(ref["mean_cell_um"])], rtol=0, atol=1e-12)
    return mask.sum(-1), *means


def summarize(out):
    nt, toward, away = observations()
    signs = (toward > 0) & (away < 0)
    strict = (toward > 2) & (away < -2)
    assert np.all(strict <= signs)
    cells, prep, summary = [], [], []
    pa = away.mean(axis=2)
    for i, stage in enumerate(STAGES):
        for j, group in enumerate(PREPS):
            for k in range(8):
                ix = i, j, k
                cells.append(dict(stage=stage, prep=group, cell=k+1, n_toward=nt[ix],
                    n_away=6-nt[ix], toward_um=toward[ix], away_um=away[ix],
                    both_signs=int(signs[ix]), both_gt2=int(strict[ix])))
            prep.append(dict(stage=stage, prep=group, cells=8, toward_um=toward[i,j].mean(),
                away_um=pa[i,j], both_signs=signs[i,j].sum(), both_gt2=strict[i,j].sum()))
        lo, hi = limits(pa[i])
        summary.append(dict(stage=stage, cells=64, preparations=8, toward_um=toward[i].mean(),
            away_um=away[i].mean(), away_low_um=lo, away_high_um=hi,
            n_toward_positive=(toward[i]>0).sum(), n_away_negative=(away[i]<0).sum(),
            both_signs=signs[i].sum(), both_gt2=strict[i].sum(),
            n_preps_both_means=((toward[i].mean(1)>0) & (pa[i]<0)).sum()))
    save(out, "joint_cells.csv", cells)
    save(out, "joint_preparations.csv", prep)
    save(out, "joint_summary.csv", summary)
    paired = []
    for j, i in combinations(range(len(STAGES)), 2):
        # Each element is one complete preparation's matched difference.
        for name, matrix in (("away_um", pa), ("toward_um", toward.mean(axis=2)),
                             ("both_signs_pp", 100*signs.mean(axis=2)),
                             ("both_gt2_pp", 100*strict.mean(axis=2))):
            difference = matrix[i]-matrix[j]
            lo, hi = limits(difference)
            paired.append(dict(stage=STAGES[i], reference=STAGES[j], metric=name,
                difference=difference.mean(), lower=lo, upper=hi,
                **{f"prep_{g}":v for g,v in zip(PREPS, difference)}))
            if name == "away_um" and i in (7,9,10) and j in (0,6,7,9):
                print(STAGES[i], "minus", STAGES[j], np.round([difference.mean(),lo,hi],4))
    save(out, "joint_contrasts.csv", paired)
    return summary


def speeds(out):
    measurements, model = rows("published_speeds.csv"), rows("approach_speeds.csv")
    assert len(measurements) == 6 and len(model) == 18
    observed, sem, simulated, errors = {}, {}, {}, []
    for year in YEARS:
        def get(source, dose):
            item, = [r for r in source if int(r["study"]) == year and int(r["dose_mM"]) == dose]
            return item
        a = [get(measurements, d) for d in DOSES]
        observed[year] = np.array([float(r["mean_um_min"]) for r in a])
        sem[year] = np.array([float(r["sem_um_min"]) for r in a])
        for stage in SPEED:
            b = [get([r for r in model if r["stage"] == stage], d) for d in DOSES]
            y = np.array([float(r["simulated_um_min"]) for r in b])
            simulated[year,stage] = y
            err = np.abs(y - observed[year])
            np.testing.assert_array_equal(observed[year], [float(r["published_um_min"]) for r in b])
            np.testing.assert_allclose(err, [float(r["absolute_error"]) for r in b], rtol=0, atol=1e-12)
            errors.append(dict(study=year, stage=stage, n_doses=3, mae_um_min=err.mean()))
    save(out, "speed_errors.csv", errors)
    return observed, sem, simulated


def archives(root):
    """Check prior CSVs without writing to the original project."""
    import compare
    from unittest.mock import patch
    def compare_rows(name, data):
        source = rows(name)
        assert len(data) == len(source)
        for a, b in zip(data, source):
            assert a.keys() == b.keys()
            for key in a:
                if key == "source":
                    assert a[key].replace("\\","/") == b[key].replace("\\","/")
                elif isinstance(a[key], str):
                    assert a[key] == b[key]
                else:
                    assert abs(float(a[key]) - float(b[key])) < 1e-10
        print(name, len(source), "rows agree with the development data.")
    with patch.object(compare, "RESULTS", root), patch.object(compare, "save", compare_rows):
        compare.score()
        compare.speed()
    # Independently score each primary tip at its own stopping time.
    data = rows("approach_speeds.csv")
    for stage, folder, stem in compare.cases:
        if stage not in SPEED:
            continue
        for dose in DOSES:
            with np.load(root/folder/"runs"/f"{stem}_{dose*1000}_40_245.npz",allow_pickle=False) as z:
                tips = z["tips"]
                np.testing.assert_array_equal(z["groups"], PREPS)
            assert tips.shape == (721,64,6,2)
            for year, window, seconds in ((2019,20,30), (2024,30,20)):
                paths = tips[:window*12+1:seconds//5].transpose(1,2,0,3)
                preps = []
                for block in np.split(paths, 8):
                    scores = []
                    for cell in block:
                        accepted = []
                        for path in cell:
                            d = np.linalg.norm(path,axis=1)
                            hit = np.flatnonzero(d <= 2)
                            end = hit[0] if len(hit) else len(path)-1
                            if d[0]>2 and d[end]<d[0]:
                                length = np.linalg.norm(np.diff(path[:end+1],axis=0),axis=1).sum()
                                accepted.append(length*60/(end*seconds))
                        if year == 2019:
                            scores.extend(accepted)
                        elif len(accepted) >= 3:
                            scores.append(np.mean(accepted))
                    if len(scores) >= (3 if year == 2019 else 1):
                        preps.append(np.mean(scores))
                ref, = [r for r in data if r["stage"] == stage and int(r["study"]) == year
                        and int(r["dose_mM"]) == dose]
                np.testing.assert_allclose(np.mean(preps),float(ref["simulated_um_min"]),rtol=0,atol=1e-10)
                print(year,stage,dose,"mM",len(preps),"eligible preparations")
    print("All 18 approach scores independently recovered from trajectories.")


def figure(out, summary, measured):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    ink, grey, rule = "#172e44", "#476176", "#d4dfe4"
    teal, rust, navy = "#00765f", "#b14a19", "#384678"
    light = "#a6bfd2"
    mpl.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42,
        "font.size":8, "text.color":ink, "axes.labelcolor":ink, "axes.axisbelow":True,
        "axes.spines.top":False, "axes.spines.right":False, "axes.edgecolor":grey,
        "axes.linewidth":.6, "xtick.color":grey, "ytick.color":grey,
        "xtick.labelsize":7.5, "ytick.labelsize":7.5, "xtick.major.size":2.5,
        "ytick.major.size":2.5, "grid.color":rule, "grid.linewidth":.45})
    # Avoid a one-pixel truncation of 4.6 * 400 in floating-point raster export.
    fig = plt.figure(figsize=(6.45, np.nextafter(4.6, np.inf)), facecolor="white")
    w,h = fig.get_size_inches()*72

    def label(x,y,text,sz=7.6,color=ink,bold=False,ha="left"):
        fig.text(x/w, 1-y/h, text, ha=ha, va="center", fontsize=sz,
                 color=color, weight="bold" if bold else "normal")

    def panel(x,y,width,height):
        return fig.add_axes([x/w,1-(y+height)/h,width/w,height/h])

    observed, sem, predicted = measured
    handles = [Line2D([],[],marker="o",ms=4.3,color=ink,lw=1.3,label="Published mean ± SEM")]
    styles = ((navy,"s",":","Priority"), (rust,"^","--","Stabilisation + inhibition"),
              (teal,"D","-","Contact feedback"))
    for color, marker, ls, title in styles:
        handles.append(Line2D([],[],marker=marker,ms=4,linestyle=ls,mfc="white",
                              color=color,lw=1.3,label=title))
    for index,year in enumerate(YEARS):
        shift = index*232
        label(4+shift,8,("A   2024   Six-month APOE3, 30 min",
                         "B   2019   Controls, 20 min")[index],9.3,bold=True)
        ax = panel(35+shift,21,185,78)
        if year == 2024:
            ax.set(ylim=(.7,1.91),yticks=(.8,1,1.2,1.4,1.6,1.8))
        else:
            ax.set(ylim=(0,6),yticks=range(7))
        ax.set(xticks=range(3),xticklabels=DOSES,xlim=(-.27,2.27))
        ax.set_ylabel("Speed (µm/min)",labelpad=3)
        ax.grid(axis="y")
        ax.set_xlabel("Pipette ATP (mM)",labelpad=1.5)
        x = np.arange(3)
        ax.errorbar(x-.15,observed[year],yerr=sem[year],color=ink,lw=1.2,elinewidth=.95,
                    marker="o",ms=3.5,capsize=3.4,zorder=4)
        for j, stage in enumerate(SPEED):
            color,marker,ls,_ = styles[j]
            axis_x = x-.05+.1*j
            ax.plot(axis_x,predicted[year,stage],lw=1.2,ls=ls,color=color)
            ax.plot(axis_x,predicted[year,stage],ls="none",color=color,marker=marker,
                    ms=4,mfc="white",mew=1.0,zorder=5)
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,1-135/h),ncol=4,
               frameon=False,handlelength=2.1,handletextpad=.5,columnspacing=1.4,fontsize=7.6)

    label(4,154,"C   Extension and retraction in the same cell",9.3,bold=True)
    label(279,154,"D   Away-facing processes",9.3,bold=True)
    label(4,168,"3 mM, 20 min",7.5,grey,True)
    label(160,168,"Cells out of 64",7.4,grey,True,"center")
    label(221,168,"Signs",7.4,grey,True,"center")
    label(251,168,">2 µm",7.4,teal,True,"center")
    label(350,168,"Mean and 95% interval",7.4,grey,True,"center")
    label(457,168,"µm",7.4,grey,True,"right")
    gap = 11.55
    first = 181
    compare = panel(279,first-gap/2,146,11*gap)
    bars = panel(115,first-gap/2,90,11*gap)
    for axis in (compare,bars):
        axis.set(ylim=(10.5,-.5),yticks=[])
        axis.spines["left"].set_visible(False)
        axis.grid(axis="x")
        for y in (.5, 2.5, 4.5, 6.5, 8.5):
            axis.axhspan(y,y+1,color="#f4f7fa",zorder=-2)
    bars.set(xlim=(0,64),xticks=(0,16,32,48,64))
    compare.set(xlim=(-6,0),xticks=(-6,-5,-4,-3,-2,-1,0))
    for i,r in enumerate(summary):
        y = first+i*gap
        color = {0:navy,9:rust,10:teal}.get(i,ink)
        label(4,y,SHORT[i],7.45,color,i in (0,9,10))
        bars.barh(i,r["both_signs"],height=.59,color=light)
        bars.barh(i,r["both_gt2"],height=.59,color=teal)
        label(221,y,str(r["both_signs"]),7.6,grey,False,"center")
        label(251,y,str(r["both_gt2"]),7.6,teal,True,"center")
        m, lo, hi = r["away_um"], r["away_low_um"], r["away_high_um"]
        compare.errorbar(m,i,xerr=[[m-lo],[hi-m]],color=color,marker="o",ms=3.7,
                         capsize=2,elinewidth=1.1,markeredgewidth=.85)
        label(457,y,f"{m:.2f}".replace("-","−"),7.5,color,i in (0,9,10),"right")
    for x, color, text in ((4,light,"Both signs (full bar)"),(107,teal,"Both changes >2 µm")):
        fig.add_artist(Rectangle((x/w,1-325/h),10/w,5/h,transform=fig.transFigure,
                                  facecolor=color,edgecolor="none"))
        label(x+14,322.5,text,7.5)
    label(352,322.5,"Change in length (µm)",8,ha="center")
    for ext in ("png","pdf"):
        fig.savefig(out/f"Figure_comparison.{ext}",dpi=400,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check-archives", type=Path, metavar="MODEL_RESULTS",
                     help="Optional path to the full development model/results directory.")
    cli.add_argument("--output", type=Path, default=HERE, help="Folder for new results and plots.")
    args = cli.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O to retain data assertions.")
    if args.check_archives:
        archives(args.check_archives.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    results = summarize(args.output)
    figure(args.output, results, speeds(args.output))

"""Draw Figure S2 from source_data/grid_mae.csv alone, using Matplotlib."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
TITLES = {"A": "Drive + activation", "B": "Drive alone", "C": "Activation alone",
          "D": "Pausing", "E": "Selective slowing", "F": "Uniform slowing",
          "G": "Reduced sensing", "H": "Desensitisation", "I": "Constant controls"}
INK = "#20262C"
SCALE = LogNorm(vmin=.025, vmax=2.)
BLUE = LinearSegmentedColormap.from_list("training",
        ["#0A417F", "#1667BB", "#65A6EB", "#B9D8F9", "#F0F6FD"])
STYLE = {"font.family": "DejaVu Sans", "font.size": 8.2,
         "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 6,
         "axes.linewidth": .55, "axes.edgecolor": INK, "axes.labelcolor": INK,
         "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
         "axes.titlesize": 9.3, "axes.titleweight": "normal", "axes.labelsize": 8.2,
         "axes.facecolor": "white", "figure.facecolor": "white", "text.color": INK,
         "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 7.5,
         "ytick.labelsize": 7.5, "xtick.major.size": 2., "ytick.major.size": 2.,
         "xtick.major.width": .55, "ytick.major.width": .55}


def labels(panel, x):
    if panel in "DEFG":
        return [f"{100*v:.0f}%" for v in x]
    return [f"{v:g}" for v in x]


def grid(ax, panel, data):
    xs = sorted({float(r["x"]) for r in data})
    ys = sorted({float(r["y"]) for r in data})
    n = 2 if panel == "I" else 3
    if (len(xs), len(ys), len(data)) != (n, 3, n*3):
        raise ValueError(f"Invalid grid in {panel}")
    points = {(float(r["x"]), float(r["y"])): r for r in data}
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            row = points[x, y]
            val = float(row["mae"])
            if not SCALE.vmin <= val <= SCALE.vmax:
                raise ValueError("MAE outside shared range")
            best = bool(int(row["best"]))
            fill = BLUE(SCALE(val))
            ax.add_patch(Rectangle((i, j), 1, 1, facecolor=fill, edgecolor="none"))
            light = sum(w*((v+.055)/1.055)**2.4 for w,v in
                        zip((.2126, .7152, .0722), fill[:3]))
            ink = "white" if light < .182 else "#040B11"
            if best:
                # An inset line preserves the outline for minima on boundaries.
                dx = .038*n/3
                ax.add_patch(Rectangle((i+dx, j+.057), 1-2*dx, .886,
                                       fc="none", ec=ink, lw=1.05))
            ax.text(i+.5, j+.5, f"{val:.3f}", ha="center", va="center", color=ink,
                    size=8.1, weight="bold" if best else "normal")
    ax.set_xlim(0, n)
    ax.set_ylim(0, 3)
    ax.set_xticks([i+.5 for i in range(n)], labels(panel, xs))
    ax.set_yticks([j+.5 for j in range(3)], [f"{y:.1f}" if panel in "AB" else f"{y:.2f}" for y in ys])
    ax.set_xlabel(data[0]["xlabel"], labelpad=2.5)
    ax.set_ylabel(data[0]["ylabel"], labelpad=3)
    ax.set_title(f"{panel}   {TITLES[panel]}", loc="center", pad=5., weight="normal")
    ax.tick_params(pad=2.5, direction="out")


def draw():
    with (HERE/"source_data/grid_mae.csv").open(encoding="utf8", newline="") as stream:
        data = list(csv.DictReader(stream))
    if {r["panel"] for r in data} != set(TITLES):
        raise ValueError("Figure S2 expects panels A–I")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 3, figsize=(7.15, 6.45))
        fig.subplots_adjust(left=.091, right=.976, bottom=.195, top=.948,
                            wspace=.46, hspace=.77)
        for panel, ax in zip(TITLES, axes.flat, strict=True):
            grid(ax, panel, [r for r in data if r["panel"] == panel])
        cax = fig.add_axes((.135, .058, .49, .019))
        ticks = [.025, .05, .1, .2, .5, 1., 2.]
        bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=SCALE, cmap=BLUE),
                           cax=cax, orientation="horizontal", ticks=ticks)
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor("face")
        bar.solids.set_linewidth(.35)
        bar.set_ticks(ticks, labels=["0.025", "0.05", "0.1", "0.2", "0.5", "1", "2"])
        bar.ax.xaxis.set_minor_locator(NullLocator())
        bar.ax.tick_params(pad=2)
        bar.outline.set_linewidth(.4)
        bar.ax.set_title("Training MAE (µm/min)", size=8.2, pad=4.)
        fig.add_artist(Rectangle((.696, .054), .035, .027, facecolor="white",
                                 edgecolor=INK, lw=1.05, transform=fig.transFigure))
        fig.text(.744, .0675, "Lowest MAE", ha="left", va="center", size=8.2)
        path = HERE/"figures"
        path.mkdir(exist_ok=True)
        fig.savefig(path/"figure_S2.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(path/"figure_S2.png", dpi=450)
        plt.close(fig)


if __name__ == "__main__":
    draw()

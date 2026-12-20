"""Rebuild Figure S11 from source_data/tracking_*.csv using Matplotlib only."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
INK, GRAY, PURPLE = "#20262C", "#586875", "#8246B2"
MODELS = {
    "pause11": ("Pausing", "#247DDD", "o", "-"),
    "spare11": ("Selective slowing", "#009E83", "^", "-."),
    "slow10": ("Uniform slowing", "#ED681D", "s", "--"),
    "sensing22": ("Reduced sensing", GRAY, "D", ":"),
}
RULES = {
    "arrival": ("Arrival", PURPLE, "o", "-"),
    "movie": ("Full movie", INK, "s", "--"),
}
SIGMAS = (0, .05, .1, .2)
STYLE = {"font.family":"DejaVu Sans", "pdf.fonttype":42, "font.size":8.2,
         "axes.spines.top":False, "axes.spines.right":False, "axes.grid":False,
         "axes.linewidth":.55, "axes.edgecolor":INK, "axes.titlesize":9.3,
         "axes.titleweight":"normal", "axes.labelsize":8.2, "axes.labelcolor":INK,
         "text.color":INK, "xtick.labelsize":7.5, "ytick.labelsize":7.5,
         "xtick.major.size":2.3, "ytick.major.size":2.3, "xtick.major.width":.55,
         "ytick.major.width":.55, "xtick.color":INK, "ytick.color":INK,
         "xtick.major.pad":2.5, "ytick.major.pad":2.5}


def read(name):
    with (HERE / "source_data" / f"tracking_{name}.csv").open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def curve(ax, table, field, style, scale=1, **where):
    rows = sorted((row for row in table if all(row[k] == v for k,v in where.items())),
                  key=lambda r: float(r["sigma_um"]))
    x = tuple(float(row["sigma_um"]) for row in rows)
    if x != SIGMAS:
        raise ValueError((field, where, x))
    label, color, mark, ls = style
    ax.plot(x, [scale * float(row[field]) for row in rows], label=label, color=color,
            marker=mark, ls=ls, lw=1.32, ms=3.6, mfc="white", mew=1.0)


def draw():
    plt.rcParams.update(STYLE)
    scores, doses, contrasts = [read(n) for n in ("scores", "by_dose", "contrast")]
    high = [r for r in doses if int(r["dose_uM"]) == 10000]
    fig, axes = plt.subplots(3, 3, figsize=(7.15, 6.45))
    fig.subplots_adjust(left=.092, right=.976, top=.95, bottom=.127, wspace=.52, hspace=.68)
    panels = (
        ("Rising, 2019", "Speed (µm/min)", (2, 5.85), [2, 3, 4, 5]),
        ("Arrival fit, 2024", "MAE (µm/min)", (0, .62), [0, .2, .4, .6]),
        ("Movie fit, 2024", "MAE (µm/min)", (0, .62), [0, .2, .4, .6]),
        ("Responder eligibility", "Changed tips per 48", (-.04, .9), [0, .2, .4, .6, .8]),
        ("First contact", "Changed tips per 48", (-.15, 3.4), [0, 1, 2, 3]),
        ("Low motion, 10 mM", "Intervals (%)", (0, 64), [0, 20, 40, 60]),
        ("Active speed change", "10 − 1 mM (µm/min)", (-.83, .03), [-.8, -.6, -.4, -.2, 0]),
        ("Low motion change", "10 − 1 mM (pp)", (0, 27), [0, 5, 10, 15, 20, 25]),
        ("Active speed gap", "Difference (µm/min)", (0, .62), [0, .2, .4, .6]),
    )
    for ax, letter, (title, yl, bounds, ticks) in zip(axes.flat, "ABCDEFGHI", panels):
        ax.set_title(f"{letter}   {title}", pad=6)
        ax.set(ylabel=yl, ylim=bounds, yticks=ticks, xlabel="Error SD (µm)", xlim=(-.011, .212))
        ax.set_xticks(SIGMAS, labels=["0", "0.05", "0.10", "0.20"])
    a,b,c,d,e,f,g,h,i = axes.flat
    target, = {float(r["article_um_min"]) for r in high if r["study"] == "2019"}
    for rule, style in RULES.items():
        curve(a, high, "path", style, study="2019", key="rise11", endpoint=rule)
        curve(i, contrasts, "delta_active_pause_minus_spare", style, study="2024", endpoint=rule)
    a.axhline(target, color=GRAY, ls=":", lw=1.1, label="Article")
    for ax, loc in ((a, "center"), (i, "upper right")):
        ax.legend(loc=loc, frameon=False, fontsize=7.2, borderaxespad=.16,
                  handlelength=1.68, labelspacing=.25, handletextpad=.44)
    for model, style in MODELS.items():
        for ax, rule in ((b, "arrival"), (c, "movie")):
            curve(ax, scores, "mae_um_min", style, study="2024", key=model, endpoint=rule)
        for ax, data, field, scale in (
            (d, high, "changed_responders", 1),
            (e, high, "changed_first_hit", 1),
            (f, high, "slow", 100),
            (g, scores, "delta_active", 1),
            (h, scores, "delta_slow", 100),
        ):
            curve(ax, data, field, style, scale, study="2024", key=model, endpoint="arrival")
    fig.legend(*b.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.52, .009),
               ncol=4, frameon=False, handlelength=2.4, columnspacing=1.4, handletextpad=.55)
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "figure_S11.pdf", metadata={"CreationDate":None})
    fig.savefig(folder / "figure_S11.png", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    draw()

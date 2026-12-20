"""Draw Figure S6 from the four source_data/tissue_*.csv files alone."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
INK, BLUE, ORANGE = "#20262C", "#247DDD", "#ED681D"
TEAL, PURPLE = "#009E83", "#8246B2"
ZERO = r"Zero A$_{2\mathrm{A}}$"
STYLE = {
    "font.family":"DejaVu Sans", "font.size":8.2, "mathtext.fontset":"dejavusans",
    "axes.facecolor":"white", "figure.facecolor":"white", "savefig.facecolor":"white",
    "pdf.fonttype":42, "ps.fonttype":42, "pdf.compression":6, "axes.linewidth":.55,
    "axes.spines.top":False, "axes.spines.right":False, "axes.grid":False,
    "axes.titlesize":9.3, "axes.titleweight":"normal", "axes.titlepad":5.,
    "axes.labelsize":8.2, "axes.labelpad":2., "xtick.labelsize":7.5, "ytick.labelsize":7.5,
    "xtick.major.size":2., "ytick.major.size":2., "xtick.major.width":.55, "ytick.major.width":.55,
    "xtick.major.pad":2., "ytick.major.pad":2., "legend.frameon":False,
    "text.color":INK, "axes.edgecolor":INK, "axes.labelcolor":INK, "xtick.color":INK,
    "ytick.color":INK, "lines.solid_capstyle":"round",
}


def rows(key):
    with (HERE/"source_data"/f"tissue_{key}.csv").open(encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def paths():
    tracks = {}
    with (HERE/"source_data"/"tissue_paths.csv").open(encoding="utf8",newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[3:] != [f"{k}_{i:02}_um" for i in range(40) for k in ("x","y")]:
            raise ValueError("The path columns must be ordered x,y pairs")
        for group,arm,t,*coords in reader:
            series = tracks.setdefault((int(group),arm), [])
            if int(t) != 5*len(series):
                raise ValueError("Nonconsecutive path samples")
            series.append(coords)
    return {key:np.asarray(v, float).reshape(2161,40,2) for key,v in tracks.items()}


def title(ax, letter, text):
    ax.set_title(f"{letter}   {text}", loc="center")


def tissue(ax, letter, group, arm, coordinates, obstacles):
    color = BLUE if arm=="intact" else ORANGE
    condition = "intact" if arm=="intact" else ZERO.replace("Zero", "zero")
    title(ax, letter, f"Layout {group}, {condition}")
    for row in obstacles:
        if int(row["group"])==group:
            ax.add_patch(Circle((float(row["x_um"]),float(row["y_um"])),
                                float(row["radius_um"]),facecolor="#E0E4E8",
                                edgecolor="#BFC6CD",lw=.27,zorder=1))
    xy = coordinates[group,arm]
    # Adjacent segments share one endpoint. Every 5 s sample is retained.
    for i, alpha in enumerate((.35, .45, .55, .65, .80, .95)):
        segment = xy[360*i:360*(i+1)+1].transpose(1,0,2)
        ax.add_collection(LineCollection(segment, colors=color, linewidths=.58,
                                         alpha=alpha, zorder=2, capstyle="round"))
    ax.scatter(*xy[0].T, s=5.2, facecolors="white",edgecolors="#46535F",linewidths=.45,
               zorder=3,clip_on=False)
    for x,y in xy[-1]:
        ax.add_patch(Circle((x,y),5.,facecolor=color,edgecolor="white",lw=.23,zorder=4))
    ax.set(xlim=(0,600),ylim=(0,400),xticks=[0,200,400,600],yticks=[0,200,400],
           xlabel="Distance from ATP wall (µm)",ylabel="y (µm)")
    ax.set_aspect("equal",adjustable="box")


def time_axis(ax, limit, ticks, ylabel):
    ax.set(xlim=(0,180),xticks=[0,60,120,180],ylim=(0,limit),yticks=ticks,
           xlabel="Time (min)",ylabel=ylabel)


def separation(ax, letter, group, data):
    title(ax,letter,f"Layout {group}, separation")
    time_axis(ax,185,[0,50,100,150],"Mean separation (µm)")
    labels = (("middle",PURPLE,"100 to <250 µm",8 if group==8 else 42,155 if group==8 else 122),
              ("near",TEAL,"<100 µm",82 if group==8 else 118,83 if group==8 else 50),
              ("far",INK,"≥250 µm",116 if group==8 else 65,31 if group==8 else 26))
    for band,color,text,x,y in labels:
        ax.plot(data["time_s"]/60., data[f"gap_{group}_{band}_um"],lw=1.45,color=color)
        ax.text(x,y,text,color=color,ha="left",va="center",fontsize=7.5)


def course(ax, letter, key, data):
    if key=="path":
        title(ax,letter,"Distance travelled")
        time_axis(ax,280,[0,100,200],"Mean path length (µm)")
    else:
        title(ax,letter,"Amoeboid state")
        time_axis(ax,85,[0,20,40,60,80],"Cells in state A")
    for arm,color,label in (("intact",BLUE,"Intact"),("block",ORANGE,ZERO)):
        ax.plot(data["time_s"]/60.,data[f"{key}_{arm}"+("_um" if key=="path" else "")],
                color=color,label=label,lw=1.55 if arm=="intact" else 1.24,
                drawstyle="steps-post" if key=="amoeboid" else "default",
                ls="-" if arm=="intact" else (0,(3.2,1.9)))
    if key=="path":
        ax.legend(loc="upper left",fontsize=7.5,handlelength=1.6,handletextpad=.4,
                  labelspacing=.3,borderpad=.1,borderaxespad=.3)


def paired_states(ax):
    title(ax,"I","Paired states at 3 h")
    names = ("S","R","A")
    counts = np.zeros((3,3), int)
    for row in rows("states"):
        counts[names.index(row["state_block"]),names.index(row["state_intact"])]+=1
    if counts.sum()!=80:
        raise ValueError("Expected 80 matched pairs")
    cmap = LinearSegmentedColormap.from_list("states",["#F7F6FA","#D5B9E9",PURPLE,"#552185"])
    for (j,i), count in np.ndenumerate(counts):
        fill = cmap(count/counts.max())
        brightness = np.dot(fill[:3], (.2126,.7152,.0722))
        ax.add_patch(Rectangle((i,2-j),1,1,facecolor=fill,
                               edgecolor="none"))
        ax.text(i+.5,2.5-j,str(count),ha="center",va="center",fontsize=9.,
                color="white" if brightness<.52 else (INK if count else "#85838E"))
    ax.set(xlim=(0,3),ylim=(0,3),xlabel="Intact state",ylabel=ZERO+" state")
    ax.set_xticks(np.arange(3)+.5,labels=names)
    ax.set_yticks(np.arange(3)+.5,labels=names[::-1])
    ax.tick_params(length=0,pad=3)


def main():
    xy = paths()
    obstacles = list(rows("obstacles"))
    data = np.genfromtxt(HERE/"source_data"/"tissue_motion.csv", delimiter=",", names=True)
    if len(data)!=2161 or len(obstacles)!=120:
        raise ValueError("Incomplete wall samples")
    with plt.rc_context(STYLE):
        width,height = 7.15,6.06
        fig = plt.figure(figsize=(width,height))
        axes = [[fig.add_axes([x/width,y/height,1.76/width,h/height])
                 for x in (.52,2.86,5.21)]
                for y,h in ((4.55,1.76*2/3),(2.56,1.76*2/3),(.47,1.34))]
        for i,(group,letters) in enumerate(((8,"ABC"),(9,"DEF"))):
            for j,arm in enumerate(("intact","block")):
                tissue(axes[i][j],letters[j],group,arm,xy,obstacles)
            separation(axes[i][2],letters[2],group,data)
        course(axes[2][0],"G","path",data)
        course(axes[2][1],"H","amoeboid",data)
        paired_states(axes[2][2])
        out = HERE/"figures"
        out.mkdir(exist_ok=True)
        fig.savefig(out/"figure_S6.pdf")
        fig.savefig(out/"figure_S6.png",dpi=450)
        plt.close(fig)


if __name__=="__main__":
    main()

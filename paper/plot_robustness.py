"""Redraw Figure S9 from the four robust_*.csv files and Matplotlib only."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, TEAL, PURPLE = "#247DDD", "#ED681D", "#009E83", "#8246B2"
INK, GRAY = "#20262C", "#586875"
COLORS = dict(rise=PURPLE,drive="#997DD3",slow=ORANGE,pause=BLUE,spare=TEAL,sensing=GRAY)
LABEL = dict(rise="Both",drive="Drive",slow="Uniform",pause="Pausing",spare="Selective",sensing="Sensing")
FALL = ("slow","pause","spare","sensing")
STYLE = {"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":8.2,
         "axes.spines.top":False,"axes.spines.right":False,"axes.grid":False,
         "axes.linewidth":.55,"axes.edgecolor":INK,"axes.titlesize":9.3,
         "axes.titleweight":"normal","axes.labelsize":8.2,"axes.labelcolor":INK,
         "text.color":INK,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
         "xtick.major.size":2.3,"ytick.major.size":2.3,"xtick.major.width":.55,
         "ytick.major.width":.55,"xtick.color":INK,"ytick.color":INK,
         "xtick.major.pad":2.5,"ytick.major.pad":2.5}


def read(name):
    with (HERE/f"source_data/robust_{name}.csv").open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def legend(ax,loc):
    ax.legend(loc=loc,frameon=False,fontsize=7.,borderaxespad=.12,handlelength=1.25,
              labelspacing=.24,handletextpad=.4)


def selections(axes):
    rows = {r["family"]:r for r in read("selection") if r["family"] in COLORS}
    names = ("rise","drive",*FALL)
    ys = [5.45,4.45,3,2,1,0]
    for i,(ax,column) in enumerate(zip(axes,("selection","movie_selection","minimax_selection"))):
        for y,k in zip(ys,names):
            v = 100*float(rows[k][column])
            ax.barh(y,v,height=.59,color=COLORS[k],lw=0)
            ax.text(v+2.5 if v<78 else v-2.,y,f"{v:.1f}" if v not in (0,100) else str(int(v)),
                    fontsize=7.3,color=INK if v<78 else "white",ha="left" if v<78 else "right",va="center")
        ax.axhline(3.72,color="#C8D0D6",lw=.55)
        ax.set(xlim=(0,101),ylim=(-.56,6),xticks=[0,25,50,75,100],xlabel="Selected (%)")
        ax.set_yticks(ys,labels=[LABEL[k] for k in names] if i==0 else [""]*len(ys))
        ax.tick_params(axis="y",length=0)
    for y,year in ((4.95,"2019"),(1.5,"2024")):
        axes[0].text(-.403,y,year,va="center",ha="center",rotation=90,fontsize=7.6,
                     transform=axes[0].get_yaxis_transform())


def omitted(axes):
    data = read("omitted")
    for ax,year in zip(axes,("2019","2024")):
        for i,(key,color,label,mark,ls) in enumerate((("separate",BLUE,"Separate","o","-"),
                                                      ("shared",ORANGE,"Shared","s","--"))):
            z = sorted((r for r in data if r["study"]==year and r["choice"]==key),
                       key=lambda r:int(r["dose_mM"]))
            if i==0:
                ax.plot([-.08,.92,1.92],[float(r["target"]) for r in z],color=INK,ls="none",
                        marker="D",ms=3.4,label="Article")
            ax.plot([x+.08*i for x in range(3)],[float(r["prediction"]) for r in z],
                    color=color,marker=mark,ms=3.7,mfc="white",mew=1.,lw=1.15,ls=ls,label=label)
        ax.set(xlim=(-.23,2.24),ylabel="Speed (µm/min)",xlabel="Omitted ATP (mM)")
        ax.set_xticks([0,1,2],labels=["1","3","10"])
    axes[0].set(ylim=(.8,5.85),yticks=[1,2,3,4,5])
    axes[1].set(ylim=(.8,1.81),yticks=[.8,1.,1.2,1.4,1.6,1.8])
    legend(axes[0],"upper left")


def targets(ax):
    data = {r["family"]:r for r in read("targets")}
    y = [3,2,1,0]
    for j,key in zip(y,FALL):
        x = [float(data[key][k]) for k in ("article_mae","plot_mae")]
        ax.plot(x,[j,j],lw=1.1,color="#9AA5AD",zorder=1)
    for key,mark,col,name in (("article_mae","D",INK,"Text"),("plot_mae","o",TEAL,"Graph*")):
        ax.plot([float(data[k][key]) for k in FALL],y,marker=mark,ls="none",ms=4.,
                color=col,label=name)
    ax.set_yticks(y,labels=[LABEL[k] for k in FALL])
    ax.set(ylim=(-1.45,3.55),xlim=(0,.082),xticks=[0,.02,.04,.06,.08],xlabel="MAE (µm/min)")
    ax.tick_params(axis="y",length=0)
    ax.legend(loc="lower center",ncol=2,frameon=False,fontsize=7.,borderaxespad=.05,
              handlelength=.9,handletextpad=.4,columnspacing=1.1)


def paired(axes):
    data = {(r["family"],r["contrast"]):r for r in read("paired")}
    names = ("slow","spare","sensing")
    opts = (("mae",1.,(-.013,.079),[0,.02,.04,.06],"ΔMAE (µm/min)"),
            ("dose_change_active",1.,(-.875,.06),[-.8,-.6,-.4,-.2,0],"Difference (µm/min)"),
            ("dose_change_slow",100.,(-22.,1.5),[-20,-15,-10,-5,0],"Difference (pp)"))
    for i,(ax,(field,scale,limits,ticks,xname)) in enumerate(zip(axes,opts)):
        ax.axvline(0,ls=(0,(3,2)),lw=.7,color=GRAY)
        for y,k in zip((2,1,0),names):
            p = data[k,field]
            m,l,u = [scale*float(p[stat]) for stat in ("delta","low","high")]
            ax.errorbar(m,y,xerr=[[m-l],[u-m]],color=COLORS[k],elinewidth=1.25,
                        marker="o",ms=4,capsize=2.6,capthick=.9)
            s = f"{m:+.3f}" if scale==1 else f"{m:+.1f}"
            ax.text(m,y+.145,s.replace("-","−"),fontsize=7.2,ha="center",va="bottom",
                    bbox=dict(facecolor="white",edgecolor="none",pad=.45))
        ax.set(ylim=(-.37,2.68),xlim=limits,xticks=ticks,xlabel=xname)
        ax.set_yticks([2,1,0],labels=[LABEL[k] for k in names] if i==0 else [""]*3)
        ax.tick_params(axis="y",length=0)


def draw():
    plt.rcParams.update(STYLE)
    fig,axs = plt.subplots(3,3,figsize=(7.15,6.45))
    fig.subplots_adjust(left=.112,right=.976,top=.954,bottom=.078,wspace=.51,hspace=.65)
    titles = ("Arrival stopping","Full movie","Worst error in SEM",
              "Omitted dose, 2019","Omitted dose, 2024","Targets, 2024",
              "Error vs pausing","Active speed change","Low motion change")
    for ax,letter,name in zip(axs.flat,"ABCDEFGHI",titles):
        ax.set_title(letter+"   "+name,pad=6)
    selections(axs[0])
    omitted(axs[1,:2])
    targets(axs[1,2])
    paired(axs[2])
    folder = HERE/"figures"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/"figure_S9.pdf",metadata={"CreationDate":None})
    fig.savefig(folder/"figure_S9.png",dpi=450)
    plt.close(fig)


if __name__=="__main__":
    draw()

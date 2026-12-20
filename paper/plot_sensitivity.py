"""Render Figure S8 from source_data/local_*.csv alone. Doses in the files are µM."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

HERE = Path(__file__).resolve().parent
INK, BLUE, ORANGE = "#20262C","#247DDD","#ED681D"
TEAL, PURPLE = "#009E83","#8246B2"
STYLE = {"font.family":"DejaVu Sans","font.size":8.2,"pdf.fonttype":42,"ps.fonttype":42,
         "axes.linewidth":.55,"axes.edgecolor":INK,"axes.labelcolor":INK,"axes.grid":False,
         "axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":9.3,
         "axes.titleweight":"normal","axes.labelsize":8.2,"axes.titlepad":5.,"axes.labelpad":2.,
         "axes.facecolor":"white","figure.facecolor":"white","text.color":INK,
         "xtick.color":INK,"ytick.color":INK,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
         "xtick.major.size":2.,"ytick.major.size":2.,"xtick.major.pad":2.,"ytick.major.pad":2.,
         "xtick.major.width":.55,"ytick.major.width":.55,"legend.frameon":False,
         "legend.fontsize":7.2,"legend.handletextpad":.38,"legend.handlelength":1.0,
         "legend.columnspacing":1.0,"legend.borderaxespad":0.}
LABELS = {"rise11":{"center":"Centre","gain":"Gain","half":"Half-dose","follower":"Follower"},
          "pause11":{"low":"p (low)","high":"p (high)","half":"Half-dose","capacity":"Rate"}}
MODELS = ("means","means_slow","means_slow_cv")
DOSES = (1000,3000,10000)
FILL = LinearSegmentedColormap.from_list("signed",["#B94C10","#F9E0CE","#F8F9FA","#D4E8FC","#1659A1"],
                                         N=1025)
X = np.arange(3)


def read(name):
    with (HERE/"source_data"/f"local_{name}.csv").open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def doses(ax):
    ax.set_xticks(X,["1","3","10"])
    ax.set_xlabel("Source ATP (mM)")


def heat(ax,key):
    slopes = {(r["parameter"],int(r["dose"])):float(r["slope"]) for r in read("effects")
              if r["key"]==key and r["metric"]=="pred"}
    for y,p in enumerate(LABELS[key]):
        for x,d in enumerate(DOSES):
            z = slopes[p,d]
            color = FILL(.5+np.sign(z)*np.sqrt(abs(z)/.4)*.5)
            ax.add_patch(Rectangle((x-.5,y-.5),1,1,fc=color,ec="none"))
            ax.text(x,y,f"{z:.3f}".replace("-","−"),ha="center",va="center",size=7.4,
                    color="white" if abs(z)>.28 else "#131A21")
    ax.set_xlim(-.5,2.5)
    ax.set_yticks(range(4),LABELS[key].values())
    ax.set_ylim(3.5,-.5)
    doses(ax)


def smallest(ax):
    values = {(r["key"],r["model"]):float(r["s4"]) for r in read("spectra")}
    for key,offset,col,label in [("rise11",-.18,BLUE,"Rising"),("pause11",.18,ORANGE,"Pausing")]:
        v = [values[key,m] for m in MODELS]
        ax.bar(X+offset,v,width=.31,color=col,label=label)
        for x,y in zip(X+offset,v):
            if y==0:
                ax.plot(x,0,"o",color=col,ms=3.6,clip_on=False,zorder=4)
    ax.set_ylabel("Smallest singular value")
    ax.set_xticks(X,["Means","+ Low","+ CV"])
    ax.set_xlabel("Included summaries")
    ax.set_xlim(-.5,2.5)
    ax.set_ylim(0,.565)
    ax.set_yticks([0,.2,.4],["0","0.2","0.4"])
    ax.legend(loc="upper left",ncols=2)


def vector(ax,key):
    points = {(r["parameter"],r["model"]):float(r["coordinate"]) for r in read("weak")
              if r["key"]==key}
    ax.axvline(0,ymax=.85,color="#9EA7AF",lw=.6)
    for j,(model,label,col,marker) in enumerate([("means","Means",INK,"o"),
                                                ("means_slow_cv","All nine",TEAL,"s")]):
        v = [points[p,model] for p in LABELS[key]]
        y = np.arange(4)+.24*(j-.5)
        ax.hlines(y,0,v,lw=1.1,color=col)
        ax.plot(v,y,marker=marker,ms=4,color=col,ls="",label=label)
    ax.set_yticks(range(4),LABELS[key].values())
    ax.set_xlim(-.58,1.1)
    ax.set_xticks([-.5,0,.5,1],["−0.5","0","0.5","1"])
    ax.set_ylim(3.55,-1.25)
    ax.set_xlabel("Weakest direction")
    ax.legend(loc="upper center",ncols=2)


def moves(ax,key,metric,limits,ticks,ylabel,legend=False):
    pairs = read("pairs")
    ax.axhline(0,color="#98A2AB",lw=.65,ls=(0,(3,2)))
    for arm,offset,col,marker,label in [("weak+",-.09,PURPLE,"o","Positive"),
                                       ("weak-",.09,TEAL,"s","Negative")]:
        rows = [r for r in pairs if r["key"]==key and r["arm"]==arm and r["metric"]==metric]
        data = np.array([[float(r["change"]) for r in rows if int(r["dose"])==d] for d in DOSES])
        assert data.shape==(3,4)
        ax.errorbar(X+offset,data.mean(1),yerr=data.std(axis=1,ddof=1)/2,
                    fmt=marker+"-",lw=1.05,ms=4,capsize=2.,color=col,elinewidth=.8,mew=.8,label=label)
    ax.set_ylabel(ylabel)
    ax.set_ylim(limits)
    ax.set_yticks(ticks)
    ax.set_xlim(-.35,2.35)
    doses(ax)
    if legend:
        ax.legend(loc="lower left",bbox_to_anchor=(0,.06))


def main():
    with plt.rc_context(STYLE):
        fig,axes = plt.subplots(3,3,figsize=(7.15,6.5))
        fig.subplots_adjust(left=.095,right=.978,top=.952,bottom=.079,wspace=.525,hspace=.655)
        a,b,c,d,e,f,g,h,i = axes.flat
        heat(a,"rise11")
        heat(b,"pause11")
        smallest(c)
        vector(d,"rise11")
        vector(e,"pause11")
        moves(f,"rise11","pred",(-.16,.04),[-.15,-.10,-.05,0],"Δ speed (µm/min)",True)
        moves(g,"pause11","pred",(-.035,.045),[-.02,0,.02,.04],"Δ speed (µm/min)")
        moves(h,"pause11","slow",(-.06,.06),[-.05,0,.05],"Δ low-motion fraction")
        moves(i,"pause11","cv",(-.13,.13),[-.1,0,.1],"Δ interval-speed CV")
        titles = ["Rising Δv (µm/min)","Pausing Δv (µm/min)","Fourth direction",
                  "Rising coefficients","Pausing coefficients","Rising speed",
                  "Pausing speed","Pausing low motion","Pausing variability"]
        for letter,ax,title in zip("ABCDEFGHI",axes.flat,titles):
            ax.set_title(f"{letter}   {title}",loc="center")
        dest = HERE/"figures"
        dest.mkdir(exist_ok=True)
        fig.savefig(dest/"figure_S8.pdf",metadata={"CreationDate":None,"ModDate":None})
        fig.savefig(dest/"figure_S8.png",dpi=450)
        plt.close(fig)


if __name__=="__main__":
    main()

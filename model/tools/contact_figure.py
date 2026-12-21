"""Render the main results and the matched component comparison from saved data."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

OUT=Path(__file__).resolve().parents[1]/"results"/"contact"
ink="#123046"
sub="#455f72"
rule="#d8e4e9"
teal="#007463"
blue="#324b80"
rust="#b14e18"
gray="#688394"
models={"original_on":("Original priority",blue,"-"),
        "both":("Previous model",rust,(0,(4,1.8))),
        "contact":("Contact feedback",teal,"-")}
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"text.color":ink,
                     "axes.labelcolor":sub,"axes.spines.top":False,"axes.spines.left":False,
                     "axes.spines.right":False,"axes.edgecolor":rule,
                     "xtick.color":sub,"ytick.color":sub,"pdf.fonttype":42})


def rows(name):
    with (OUT/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    series=rows("time")
    aligned=[r for r in rows("aligned_time") if r["followup_min"]=="30"]
    assert len(aligned)==361
    fig=plt.figure(figsize=(12.8,8.4),facecolor="white")
    def text(x,y,s,size=10,bold=False,color=ink,ha="left"):
        fig.text(x,y,s,fontsize=size,color=color,weight="bold" if bold else "normal",ha=ha,va="center")
    text(.043,.948,"Contact feedback helps the leading arm stay ahead",21,True)
    text(.044,.899,"10 mM ATP   /   60 µm from the source   /   5 s sampling",10.2,color=sub)
    for x,(name,c,ls) in zip((.467,.646,.821),models.values()):
        fig.add_artist(Line2D([x,x+.029],[.899,.899],color=c,ls=ls,lw=2.6,transform=fig.transFigure))
        text(x+.035,.899,name,9.7,True,c)
    for panel,left in enumerate((.044,.535)):
        text(left,.832,("A    Continuous lead from minute 8","B    Same arm still ahead after arrival")[panel],12.5,True)
        text(left,.795,("All 192 simulated cells","128 matched cells with a shared leader at arrival")[panel],10,color=sub)
        ax=fig.add_axes([left+.043,.531,.346,.225])
        ax.tick_params(length=0,pad=6,labelsize=9.3)
        ax.set_axisbelow(True)
        ax.set_ylim(0,103)
        ax.set_yticks([0,25,50,75,100])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
        ax.grid(axis="y",lw=.8,color=rule)
        ax.set_xlim(*((0,30) if panel else (10,60)))
        ax.set_xticks(np.arange(0,31,5) if panel else np.arange(10,61,10))
        ax.set_xlabel(("Minutes since first contact" if panel else "Minutes since stimulation"),labelpad=7)
        for key,(_,c,ls) in models.items():
            records=aligned if panel else [r for r in series if r["case"]==key and float(r["min"])>=10]
            t=np.array([float(r["min"]) for r in records])
            n=int(records[0]["cells"])
            y=np.array([int(r[key if panel else "held_from_8"]) for r in records])
            assert np.all(np.diff(y)<=0) and n==(128 if panel else 192)
            ax.step(t,100*y/n,where="post",lw=2.3,ls=ls,color=c)
            ax.scatter(t[-1],100*y[-1]/n,s=27,color=c,edgecolor="white",lw=.75,clip_on=False,zorder=4)
            ax.annotate(f"{y[-1]}/{n}",(t[-1],100*y[-1]/n),xytext=(8,0),textcoords="offset points",
                        color=c,weight="bold",fontsize=9.8,va="center",annotation_clip=False)
    fig.add_artist(Line2D([.044,.96],[.444,.444],color=rule,lw=1,transform=fig.transFigure))
    text(.044,.402,"C    Which contact response mattered?",12.5,True)
    text(.044,.363,"Uninterrupted leads to 60 min with matched receptor draws",9.7,color=sub)
    records=rows("ablation")
    table=[("both","Previous model",rust),("anchor","Anchoring only",gray),
           ("broadcast","Inhibition only",gray),("contact","Both responses",teal)]
    for j,(key,name,c) in enumerate(table):
        data=[r for r in records if r["case"]==key]
        n=sum(int(r["n"]) for r in data)
        k=sum(int(r["held60"]) for r in data)
        assert n==192
        y=.311-.049*j
        text(.044,y,name,10.2,key=="contact",c if key!="anchor" and key!="broadcast" else ink)
        for w,fill in ((.214,"#edf2f4"),(.214*k/n,c)):
            fig.add_artist(Rectangle((.193,y-.0085),w,.017,color=fill,linewidth=0,transform=fig.transFigure))
        text(.42,y,f"{k}/{n}",10.1,True,c)
    text(.535,.402,"D    How much did other arms move?",12.5,True)
    text(.535,.363,"Mean per tip during the 15 min after arrival in 187 matched cells",9.7,color=sub)
    m=rows("motion")
    text(.535,.313,"Other five primary tips",9.6,True,sub)
    text(.83,.313,"Previous",9.6,True,rust,"right")
    text(.956,.313,"Contact",9.6,True,teal,"right")
    for j,(key,name) in enumerate((("path_um","Distance traveled"),("net_growth_um","Net change in length"),
                                     ("fraction_over_0p01um","Steps moving >0.01 µm"))):
        y=.263-.049*j
        text(.535,y,name,10.2)
        for case,x,c in (("both",.83,rust),("contact",.956,teal)):
            arr=[float(r[key]) for r in m if r["case"]==case]
            assert len(arr)==935
            v=np.mean(arr)
            val=[f"{v:.2f} µm",f"{v:+.2f} µm".replace("-","−"),f"{v:.1%}"][j]
            text(x,y,val,10.2,True,c,"right")
    fig.add_artist(Line2D([.044,.96],[.119,.119],color=rule,lw=1,transform=fig.transFigure))
    text(.044,.083,"A lead requires ≥5 µm of growth and a ≥2 µm advantage over every other primary at each sample. Only the original model assigns priority.",9.3,color=sub)
    text(.044,.052,"Panel B includes cells that kept the same arm ahead through contact in all three models. Panel D requires the same single arm to arrive first in both models.",9.3,color=sub)
    for fmt,dpi in (("pdf",180),("png",170),("preview",95)):
        fig.savefig(OUT/("preview.png" if fmt=="preview" else "contact."+fmt),dpi=dpi)
    plt.close(fig)


if __name__=="__main__":
    main()

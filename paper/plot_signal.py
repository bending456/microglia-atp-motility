"""Render Figure S1 with Matplotlib and NumPy from the two signal CSVs only."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE/"source_data"
BLUE, ORANGE, TEAL, PURPLE, INK = "#247DDD", "#ED681D", "#009E83", "#8246B2", "#303840"
RATES = ((1, BLUE), (10, ORANGE))
SHAPES = (("Fast",TEAL,"o"), ("BDF",PURPLE,"s"))


def read(stem):
    return np.genfromtxt(DATA/("signal_"+stem+".csv"), names=True, delimiter=",",
                         dtype=None, encoding="utf8")


def trace(data, solver, fold):
    y = data[(data["solver"]==solver) & (data["desens_fold"]==fold)]
    if not np.all(np.diff(y["t_s"])>0.) or y["t_s"][0]!=0. or y["t_s"][-1]!=180.:
        raise ValueError("Incomplete time course")
    return y


def frame(ax, title, ylabel, xlabel="Time (s)"):
    ax.set_title(title, fontweight="normal", pad=6)
    ax.set_ylabel(ylabel, labelpad=2.5)
    ax.set_xlabel(xlabel, labelpad=2.2)


def time_axis(ax):
    ax.set_xlim(-3,183)
    ax.set_xticks([0,60,120,180])
    ax.axvline(120, color="#87919A", lw=.65, ls=(0,(3,2)), zorder=.5)


def trajectories(ax, data, key, paired=True):
    # Curves are accepted BDF states. Hollow symbols are the fast outputs.
    for fold,col in (RATES if paired else RATES[:1]):
        b = trace(data,"BDF",fold)
        c = trace(data,"Fast",fold)
        ax.plot(b["t_s"],b[key],lw=1.2,color=col,label=f"{fold}×")
        stride = 1 if key=="P2X4_g_rel" else 3
        show = c[stride::stride]
        if key=="P2X4_g_rel":
            show = show[show["t_s"]<=30]
        ax.plot(show["t_s"],show[key],ls="none",color=col,
                marker="o" if fold==1 else "^",mfc="white",mew=.8,ms=3.15)


def legend(ax, **kwargs):
    ax.legend(frameon=False, handlelength=1.45, handletextpad=.45, borderaxespad=.2,
              labelspacing=.23, fontsize=7.4, **kwargs)


def build():
    data, checks = read("traces"), read("receptors")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.2,"pdf.fonttype":42,
        "axes.titlesize":9.3,"axes.labelsize":8.2,"axes.linewidth":.6,
        "axes.spines.top":False,"axes.spines.right":False,"axes.grid":False,
        "axes.edgecolor":INK,"axes.labelcolor":INK,"text.color":INK,
        "xtick.color":INK,"ytick.color":INK,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
        "xtick.major.width":.6,"ytick.major.width":.6,"xtick.major.size":2.6,"ytick.major.size":2.6,
        "xtick.major.pad":2.2,"ytick.major.pad":2.2,"axes.facecolor":"white","figure.facecolor":"white"})
    fig, axes = plt.subplots(3,3,figsize=(7.15,6.48))
    fig.subplots_adjust(left=.079,right=.978,top=.952,bottom=.077,wspace=.445,hspace=.63)
    a,b,c,d,e,f,g,h,i = axes.ravel()
    for ax in (b,c,d,e,f,h):
        time_axis(ax)

    frame(a,"A   P2X4 opening","Relative conductance")
    trajectories(a,data,"P2X4_g_rel",False)
    a.set(xlim=(-.5,30.6),xticks=[0,10,20,30],ylim=(0,.84),yticks=[0,.2,.4,.6,.8])
    inset = a.inset_axes([.52,.52,.40,.38])
    y = trace(data,"BDF",1)
    inset.plot(y["t_s"]*1e3,y["P2X4_g_rel"],color=BLUE,lw=1.)
    inset.set(xlim=(0,200),xticks=[0,100,200],ylim=(0,.84),yticks=[0,.8])
    inset.tick_params(length=1.9,pad=1.4)
    inset.set_xlabel("Time (ms)",labelpad=.4)

    frame(b,"B   P2X7 opening","Relative conductance")
    trajectories(b,data,"P2X7_g_rel",False)
    b.set(ylim=(-.0015,.051),yticks=[0,.01,.02,.03,.04,.05])

    frame(c,"C   Cytosolic calcium","Ca²⁺ (µM)")
    trajectories(c,data,"Ca_uM")
    c.set(ylim=(0,1.32),yticks=[0,.4,.8,1.2])
    c.text(.35,.88,"100 µM ATP\n+ 5 µM ADP",transform=c.transAxes,
           ha="center",va="top",fontsize=7.4)
    c.text(.84,.88,"Washout",transform=c.transAxes,ha="center",va="top",fontsize=7.4)

    frame(d,"D   Tip P2Y₁₂","Active fraction")
    trajectories(d,data,"P2Y12_RA")
    d.set(ylim=(-.025,.82),yticks=[0,.2,.4,.6,.8])
    d.text(86,.68,"1×",color=BLUE,fontsize=8.2)
    d.text(69,.21,"10×",color=ORANGE,fontsize=8.2)

    frame(e,"E   Tip Gᵢ","Active fraction")
    trajectories(e,data,"Gi")
    e.set(ylim=(-.018,.56),yticks=[0,.1,.2,.3,.4,.5])

    frame(f,"F   Tip PIP₃","PIP₃ fraction")
    trajectories(f,data,"PIP3")
    f.set(ylim=(0,.37),yticks=[0,.1,.2,.3])

    frame(g,"G   Motor signal at 120 s","Extension gate","Desensitization (fold)")
    folds = [1,2,4,10]
    for name,color,marker in reversed(SHAPES):
        z = [trace(data,name,k) for k in folds]
        y = [x["gate"][x["t_s"]==120].item() for x in z]
        g.plot(folds,y,ls="-" if name=="BDF" else "none",lw=1.,color=color,marker=marker,
               ms=5.5 if name=="BDF" else 3.,mew=1.,mfc="white" if name=="BDF" else color,
               label=name)
    g.set_xscale("log",base=2)
    g.set_xlim(.85,11.9)
    g.set_xticks(folds,labels=folds)
    g.minorticks_off()
    g.set(ylim=(.51,.73),yticks=[.55,.6,.65,.70])
    legend(g,loc="lower left")

    frame(h,"H   Gate difference","Fast − BDF (pp)")
    h.axhline(0,ls=":",color=INK,lw=.65)
    for fold,col in RATES:
        z = trace(data,"Fast",fold)
        ref = trace(data,"BDF",fold)
        take = np.searchsorted(ref["t_s"],z["t_s"])
        np.testing.assert_array_equal(ref["t_s"][take],z["t_s"])
        h.plot(z["t_s"],100*(z["gate"]-ref["gate"][take]),color=col,
               label=f"{fold}×",lw=1.25,ls="-" if fold==1 else "--")
    h.set(ylim=(-1.3,.25),yticks=[-1.2,-.8,-.4,0])
    legend(h,loc="lower right")

    frame(i,"I   Probability balance","Max |Σp − 1|","Receptor")
    channels = ("P2X4","P2X7","P2Y","P2Y12")
    for name,color,marker in SHAPES:
        z = checks[checks["solver"]==name]
        maxima = [z["max_sum_error"][z["receptor"]==r].max() for r in channels]
        i.scatter(np.arange(4)+(-.1 if name=="Fast" else .1),maxima,label=name,marker=marker,
                  s=15 if name=="Fast" else 21,lw=1.,ec=color,
                  fc=color if name=="Fast" else "white")
    i.set_yscale("log")
    i.set_xticks(np.arange(4),labels=["P2X4","P2X7","P2Y","P2Y₁₂"])
    i.set(xlim=(-.55,3.55),ylim=(1.e-14,1.e-9),yticks=[1.e-14,1.e-12,1.e-10])
    i.minorticks_off()
    legend(i,loc="lower left")
    return fig


if __name__=="__main__":
    figure = build()
    out = BASE/"figures"
    out.mkdir(exist_ok=True)
    figure.savefig(out/"figure_S1.png", dpi=450)
    figure.savefig(out/"figure_S1.pdf", metadata={"CreationDate":None})
    plt.close(figure)

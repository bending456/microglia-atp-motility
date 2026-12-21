"""Rebuild all main figures using only the supplied CSV data."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

D=Path(__file__).resolve().parent
C=D.parents[1]/"model"/"results"/"contact"
A=D/"analysis"
P=D/"figures"
P.mkdir(exist_ok=True)
ink="#172e44"; mid="#476176"; line="#d4dfe4"
navy="#384678"; rust="#b14a19"; teal="#00765f"; ochre="#d5850c"
names={"original_on":("Priority",navy,":"),"both":("Baseline",rust,(0,(4,1.5))),"contact":("Contact feedback",teal,"-")}
mpl.rcParams.update({"font.size":8.4,"font.family":"DejaVu Sans","axes.titlesize":9.1,"axes.titleweight":"bold",
    "text.color":ink,"axes.labelcolor":ink,"axes.edgecolor":mid,"axes.linewidth":.55,"axes.spines.right":False,
    "axes.spines.top":False,"axes.titlecolor":ink,"xtick.color":mid,"ytick.color":mid,"xtick.major.size":2.7,
    "ytick.major.size":2.7,"xtick.major.width":.5,"ytick.major.width":.5,"axes.axisbelow":True,
    "legend.frameon":False,"pdf.fonttype":42,"xtick.labelsize":7.7,"ytick.labelsize":7.7})
def load(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def save(fig,n):
    for suffix,dpi in (("png",400),("pdf",320)):
        fig.savefig(P/f"Figure_{n}.{suffix}",dpi=dpi,facecolor="white")
    plt.close(fig)
def panel(fig,x,y,text):
    fig.text(x,y,text,va='center',fontsize=9.7,fontweight='bold')
def first():
    data=load(A/"example.csv")
    fig=plt.figure(figsize=(6.5,4.55))
    panel(fig,.016,.954,"A   The same starting cell in two simulations")
    for t,x in zip((0,20,45,60),(.24,.45,.66,.87)):
        fig.text(x,.879,str(t)+" min",ha="center",fontsize=8.3)
    for j,case in enumerate(("both","contact")):
        rec=[r for r in data if r['case']==case]
        f=lambda key: np.array([float(r[key]) for r in rec]).reshape(-1,6)
        color=names[case][1]
        y=.77-.202*j
        fig.text(.014,y,"Baseline" if j==0 else "Contact\nfeedback",va="center",color=color,fontweight="bold")
        for t,x in zip((0,20,45,60),(.24,.45,.66,.87)):
            ax=fig.add_axes((x-.095,y-.102,.19,.20))
            ax.set(xlim=(-29,70),ylim=(-35,35),aspect="equal")
            ax.axis("off")
            ax.add_patch(Circle((60,0),6,color=ochre,alpha=.18))
            for i in sorted(range(6),key=lambda i: int(rec[i]['early'])):
                r=rec[12*t*6+i]
                c=color if int(r["early"]) else "#657c8e"
                x1,y1,u,v,a,b=[float(r[h]) for h in ('x','y','fx','fy','tx','ty')]
                ax.plot([0,x1],[0,y1],lw=1.75 if c==color else 1.02,color=c,solid_capstyle='round')
                if int(r["live"]):
                    ax.plot([u,a],[v,b],lw=.7,color=c)
            ax.add_patch(Circle((0,0),5,color=ink,zorder=4))
            ax.add_patch(Circle((60,0),2,fc=ochre,ec=ochre,zorder=6))
            if t==0 and j==1:
                ax.plot([20,40],[-26,-26],color=ink,lw=1.5)
                ax.text(44,-26,"20 µm",va='center',fontsize=6.7)
        ax=fig.add_axes((.104+.484*j,.115,.378,.263))
        ax.set_title(("B   Baseline","C   Contact feedback")[j],loc="left",pad=6)
        g=f('gain')
        leader=f('early')[0].astype(bool)
        assert leader.sum()==1
        x=f('time_s')[:,0]/60.
        first=x[np.where(f('touching').any(1))[0][0]]
        ax.axvspan(first,60,color=ochre,alpha=.085,lw=0)
        ax.axvline(first,color=ochre,lw=.85,ls=':')
        ax.plot(x,g[:,leader],color=color,lw=1.45)
        ax.plot(x,g[:,~leader].max(1),color=mid,lw=1.2,ls="--")
        ax.set(xlim=(0,60),ylim=(-6,41),xticks=[0,15,30,45,60],yticks=[0,10,20,30,40],xlabel='Time (min)')
        if not j: ax.set_ylabel('Length gain (µm)')
        ax.grid(axis='y',color=line,lw=.5)
    fig.legend(handles=[Line2D([0],[0],color=ink,lw=1.7,label="Early leader"),Line2D([0],[0],color=mid,lw=1.2,ls="--",label="Largest other gain"),Line2D([0],[0],color=ochre,ls=":",label="First contact")],
               loc='center',bbox_to_anchor=(.51,.455),ncol=3,fontsize=7.9)
    save(fig,1)

def second():
    data=load(C/"time.csv")
    al=[r for r in load(C/"aligned_time.csv") if r["followup_min"]=="30"]
    fig=plt.figure(figsize=(6.5,4.55))
    fig.legend(handles=[Line2D([0],[0],label=name,color=c,ls=ls,lw=1.7) for name,c,ls in names.values()],
               loc='center',bbox_to_anchor=(.52,.955),ncol=3)
    for j,(label,key) in enumerate([("A   Continuous lead","held_from_8"),("B   First contact","ever_contact"),("C   Multiple processes at source","multiple_families_in_contact"),("D   Lead after contact","aligned")]):
        ax=fig.add_axes((.105+(j%2)*.483,.588-(j//2)*.468,.37,.26))
        ax.set_title(label,loc='left',pad=6)
        for case,(name,c,ls) in names.items():
            rows=al if j==3 else [r for r in data if r['case']==case and (j!=0 or float(r['min'])>=10)]
            x=np.array([float(r["min"]) for r in rows])
            y=np.array([100*int(r[case if j==3 else key])/int(r['cells']) for r in rows])
            ax.step(x,y,where="post",lw=1.55,ls=ls,color=c,zorder=3 if case=="both" else 2)
        ax.set(xlim=(10 if j==0 else 0,30 if j==3 else 60),ylim=(-2,103),yticks=[0,25,50,75,100],
               xticks=[[10,20,30,40,50,60],[0,15,30,45,60],[0,15,30,45,60],[0,5,10,15,20,25,30]][j],
               xlabel="Time from first contact (min)" if j==3 else "Time from stimulation (min)")
        if j%2==0: ax.set_ylabel('Cells (%)')
        ax.grid(axis="y",color=line,lw=.55)
    save(fig,2)

def third():
    fig=plt.figure(figsize=(6.5,4.1))
    panel(fig,.013,.948,"A   Effects on continuous leadership to 60 min")
    tab=load(A/"factorial.csv")
    ax=fig.add_axes((.38,.595,.454,.279))
    ax.axvline(0,color=mid,lw=.7,ls=":")
    for i,(lab,key) in enumerate([("Anchoring − baseline","anchor_vs_both"),("Inhibition − baseline","broadcast_vs_both"),
                         ("Both − baseline","contact_vs_both"),("Both − inhibition","contact_vs_broadcast")]):
        rec,=[r for r in tab if r['contrast']==key]
        v,l,h=[float(rec[k]) for k in ('delta_pp','lo_pp','hi_pp')]
        color=teal if i==2 else ink
        ax.plot([l,h],[i,i],lw=1.65,color=color)
        ax.scatter(v,i,marker='o',s=20,color=color,zorder=4)
        ax.text(-.038,i,lab,transform=ax.get_yaxis_transform(),ha='right',va='center',color=color)
        ax.text(1.03,i,f"{v:+.1f} pp".replace("-","−"),transform=ax.get_yaxis_transform(),ha='left',va='center',color=color)
    ax.set(xlim=(-5,36),xticks=[0,10,20,30],yticks=[],ylim=(3.5,-.5),xlabel='Paired difference (percentage points)')
    ax.spines['left'].set_visible(False)
    panel(fig,.013,.427,"B   Starting radius")
    panel(fig,.51,.427,"C   Minimum lead margin")
    ax=fig.add_axes((.102,.137,.333,.241))
    lab=['Base','Anchor','Inhib.','Both']
    ids=['both','anchor','broadcast','contact']
    for x0,src,n,color in [(-.18,load(A/'radius_summary.csv'),64,mid),(.18,load(C/'ablation.csv'),192,teal)]:
        vals=[100*sum(int(r["held60"]) for r in src if r['case']==k)/n for k in ids]
        ax.bar(np.arange(4)+x0,vals,.34,color=color,label="40 µm" if n==64 else "60 µm")
    ax.set(xticks=np.arange(4),xticklabels=lab,ylim=(0,81),yticks=[0,20,40,60,80],ylabel="Held to 60 min (%)")
    ax.legend(ncol=2,loc="upper left",fontsize=7.1,handlelength=1,columnspacing=1.1,borderaxespad=.15)
    ax.grid(axis='y',color=line,lw=.5)
    ax=fig.add_axes((.594,.137,.363,.241))
    rows=[r for r in load(A/"threshold_sensitivity.csv") if float(r['gain_um'])==5 and int(r['end_min'])==60]
    xx=[float(r['margin_um']) for r in rows]
    for j,(case,(name,c,ls)) in enumerate(names.items()):
        vals=[100*int(r[case])/int(r["n"]) for r in rows]
        ax.plot(xx,vals,ls=ls,color=c,marker=['^','s','o'][j],ms=3.3,lw=1.3)
    ax.set(xlim=(.8,5.2),ylim=(0,100),xticks=xx,yticks=[0,25,50,75,100],xlabel="Required margin (µm)",ylabel="Held to 60 min (%)")
    ax.grid(axis='y',color=line,lw=.5)
    save(fig,3)
if __name__=='__main__':
    first()
    second()
    third()

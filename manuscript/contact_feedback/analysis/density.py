"""Replot the supplied tables. With --rerun, simulate the earlier unbranched model.

Each row is an eight-cell preparation mean. Values are ratios to each cell's
initial value at the same site. Initially nearest tip identity remains fixed.
"""
import csv,sys,argparse
from pathlib import Path
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent
MODEL=HERE.parents[2]/"model"
PLOTS=HERE.parent/"figures"
GROUPS=tuple(range(245,253))
SPECIES=("P2Y12","P2X4")
TIMES=(0,1,5,10,22,30,60)


def record(mode):
    sys.path.insert(0,str(MODEL/"tools"))
    import p2feedback as fb
    from priority60_fields import prepare
    dose=10000 if mode=="focal" else 0
    if dose:
        prepare((dose,100))
    obs=[]
    class Trace(fb.base.er.MovingMembrane):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw)
            self.observe()
        def observe(self):
            n=self.counts()
            np.testing.assert_allclose(n.sum(1)+self.pool,1.5,rtol=0.,atol=1.e-9)
            obs.append((n/self.area[...,None],self.area.copy()))
        def __call__(self,*args):
            result=super().__call__(*args)
            self.observe()
            return result
    with patch.object(fb.base.er,"MovingMembrane",Trace):
        sim=fb.simulate("local",dose,60,GROUPS,mode,steps=720)
    rho,area=map(np.stack,zip(*obs))
    assert rho.shape==(721,64,61,2)
    np.testing.assert_allclose(rho[0,:,0,0],.15/.4)
    np.testing.assert_allclose(rho[0,:,1:,0],.85/.6)
    np.testing.assert_allclose(rho[0,:,:,1],1.)
    archive=fb.OUT/"illustration"/"density"/("density.npz" if dose else "zero.npz")
    if archive.is_file():
        with np.load(archive,allow_pickle=False) as z:
            np.testing.assert_array_equal(z["rho"],rho[...,0])
            np.testing.assert_array_equal(z["tips"][1:],sim["tips"][:-1])
            print(mode,"matched archived P2Y12 densities and tip positions",flush=True)
    distance=np.linalg.norm(sim["tips"][0],axis=-1)
    assert np.all(np.diff(np.sort(distance)[:,:2],axis=1)>1.e-8)
    near=distance.argmin(1)
    idx=np.arange(64)
    sites=10*near[:,None]+np.arange(1,11)
    density=rho/rho[:1]
    profile=density[:,idx[:,None],sites,:]
    other=density[:,:,10::10,:][:,np.arange(6)!=near[:,None]].reshape(721,64,5,2).mean(2)
    a=area[:,idx,sites[:,-1]]
    a=a/a[0]
    summary=[]
    profiles=[]
    for j,protein in enumerate(SPECIES):
        tip=profile[:,:,-1,j]
        items=dict(soma=density[:,:,0,j],near_tip=tip,other_tips=other[:,:,j],
                   near_tip_area=a,near_tip_amount=a*tip)
        bygroup={k:v.reshape(721,8,8).mean(2) for k,v in items.items()}
        path=profile[...,j].reshape(721,8,8,10).mean(2)
        for k,group in enumerate(GROUPS):
            head=dict(condition=mode,protein=protein,group=group)
            for f in range(721):
                summary.append(dict(**head,seconds=f*5,**{key:value[f,k] for key,value in bygroup.items()}))
            for t in TIMES:
                profiles.append(dict(**head,minute=t,**{f"bin{i+1}":v for i,v in enumerate(path[t*12,k])}))
        for t in (10,22,60):
            print(mode,protein,t,*[round(y[t*12].mean(),4) for y in bygroup.values()],
                  "base",round(path[t*12,:,0].mean(),4),flush=True)
    return summary,profiles,sim["tips"][0]


def regenerate():
    a,b,start=record("focal")
    c,d,start0=record("zero")
    np.testing.assert_array_equal(start,start0)
    for name,rows in (("density",a+c),("density_profiles",b+d)):
        with (HERE/(name+".csv")).open("w",newline="",encoding="utf8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def plot():
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ink,mid,rule="#172e44","#476176","#d4dfe4"
    teal,rust,navy="#00765f","#b14a19","#384678"
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8.3,"axes.labelcolor":ink,
        "text.color":ink,"axes.edgecolor":mid,"axes.linewidth":.55,"axes.spines.top":False,
        "axes.spines.right":False,"axes.axisbelow":True,"xtick.labelsize":7.5,"ytick.labelsize":7.5,
        "xtick.major.size":2.5,"ytick.major.size":2.5,"xtick.color":mid,"ytick.color":mid,
        "legend.frameon":False,"pdf.fonttype":42})
    def data(name,times,keys):
        with (HERE/(name+".csv")).open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==len(times)*8*4
        out=np.array([[float(r[k]) for k in keys] for r in rows]).reshape(2,2,8,len(times),-1)
        assert np.all(np.isfinite(out)) and np.all(out>0)
        np.testing.assert_allclose(out[:,:,:,0],1.)
        return out
    series=data("density",range(721),("soma","near_tip","other_tips","near_tip_area","near_tip_amount"))
    profile=data("density_profiles",TIMES,["bin"+str(b) for b in range(1,11)])
    np.testing.assert_allclose(series[:,:,:,np.array(TIMES)*12,1],profile[:,:,:,:,-1])
    labels=("P2Y₁₂","P2X₄")
    colors=(teal,rust)
    fig=plt.figure(figsize=(6.5,5.0))
    def panel(i,title):
        left=(.091,.404,.717)[i%3]
        y=.59 if i<3 else .114
        fig.text(left-.036,y+.314,title,weight="bold",fontsize=9.1)
        ax=fig.add_axes([left,y,.259,.28])
        ax.grid(axis="y",color=rule,lw=.5)
        return ax
    def key(items,y,x=.50):
        lines=[Line2D([],[],lw=1.55,color=c,ls=ls,marker=m,ms=3.4,label=label) for c,ls,m,label in items]
        fig.legend(handles=lines,loc="center",bbox_to_anchor=(x,y),ncol=len(lines),
                   handlelength=2.3,handletextpad=.45,columnspacing=1.7,fontsize=8.2)
    key([(teal,"-",None,labels[0]+"   ATP"),(rust,"-",None,labels[1]+"   ATP"),
         (teal,(0,(4,2)),None,labels[0]+"   zero ATP"),(rust,(0,(1,1.5)),None,labels[1]+"   zero ATP")],.974)
    t=np.arange(721)/12.
    for j,name in enumerate(("A   Soma","B   Initially nearest tip","C   Other five tips")):
        ax=panel(j,name)
        for k,c in enumerate(colors):
            x=series[0,k,:,:,j]
            m=x.mean(0)
            se=x.std(0,ddof=1)/np.sqrt(len(x))
            ax.fill_between(t,m-se,m+se,color=c,alpha=.18,lw=0)
            ax.plot(t,m,color=c,lw=1.5)
            ax.plot(t,series[1,k,:,:,j].mean(0),color=c,lw=1.,ls=(0,(4,2) if k==0 else (1,1.5)))
        ax.set(xlim=(0,60),xticks=(0,15,30,45,60),xlabel="Time (min)",ylim=(.52,1.66),yticks=(.6,.8,1.,1.2,1.4,1.6))
        if j==0:
            ax.set_ylabel("Density / initial density")
    marks=[(mid,(0,(4,2)),None,"Initial"),(navy,"-","^","10 min"),(teal,"-","o","22 min"),(rust,"-","s","60 min")]
    key(marks,.486,.36)
    for j,name in enumerate(("D   P2Y₁₂ along arm","E   P2X₄ along arm")):
        ax=panel(3+j,name)
        for time,(color,ls,mark,label) in zip((0,10,22,60),marks):
            z=profile[0,j,:,TIMES.index(time)].mean(0)
            ax.plot(np.arange(1,11),z,ls=ls,lw=1.35,color=color,marker=mark,ms=3.3,mew=.6)
        ax.set(ylim=(.2,1.06),yticks=(.2,.4,.6,.8,1.),xlim=(.7,10.3),xticks=(1,3,5,7,10),
               xticklabels=("Base","3","5","7","Tip"),xlabel="Segment of nearest arm")
        if j==0:
            ax.set_ylabel("Density / initial density")
    ax=panel(5,"F   Nearest tip at 60 min")
    ax.set(xlim=(-.55,2.55),ylim=(0,3.2),xticks=(0,1,2),xticklabels=("Area","Amount","Density"),yticks=(0,1,2,3))
    ax.set_xlabel("Relative to initial value")
    ax.axhline(1.,color=mid,lw=.8,ls=(0,(3,2)))
    ax.tick_params(axis="x",labelsize=7.2)
    for i,x,c,metric in ((0,0,mid,3),(0,.80,teal,4),(1,1.20,rust,4),(0,1.80,teal,1),(1,2.20,rust,1)):
        y=series[0,i,:,-1,metric].mean()
        ax.bar(x,y,width=.36 if x else .43,color=c)
        dx=0 if not x else (.06 if i else -.06)
        ax.text(x+dx,y+(.32 if metric==1 else .07),f"{y:.2f}",ha="center",va="bottom",fontsize=6.9,color=c,weight="bold")
    for i,(c,label) in enumerate(zip(colors,labels)):
        ax.text(.75,.87-.10*i,label,transform=ax.transAxes,color=c,fontsize=7.4,weight="bold")
    PLOTS.mkdir(exist_ok=True)
    for ext in ("pdf","png"):
        fig.savefig(PLOTS/("Figure_density."+ext),dpi=400,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun",action="store_true")
    if parser.parse_args().rerun:
        regenerate()
    plot()

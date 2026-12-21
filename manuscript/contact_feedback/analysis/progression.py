"""Stage comparison for the eight shared preparations, 245 through 252.

Run python -B progression.py with progression_cells.csv, NumPy and Matplotlib.
To re-extract the cell records from a complete historical trajectory collection,
add --archives PATH_TO_MODEL_RESULTS. The first archive series includes eight
additional preparations and used a different replication series. Only the 64
cells on common support are analyzed. All conditions have a focal 10 mM ATP
source 60 micrometres from the fixed somata. Autocrine source placements are
parallel alternatives. Later stages continue from mixed release.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np

HERE=Path(__file__).resolve().parent
STAGES=[
    ("membrane_compare","original_on","Original priority on"),
    ("membrane_compare","original_off","Original priority off"),
    ("membrane_compare","membrane_off","Membrane dynamics"),
    ("p2feedback","local","Local P2Y₁₂ feedback"),
    ("ramified","branch","Branching and retraction"),
    ("autocrine","soma","ATP release at soma"),
    ("autocrine","tips","ATP release at tips"),
    ("autocrine","mixed","ATP at soma and tips"),
    ("armca","arm","Arm-specific Ca²⁺ gating"),
    ("vesicle","vesicle","Vesicle turnover"),
    ("competition","combined","Resource competition"),
    ("transport","coupled","Motor transport and delivery"),
    ("stability","both","Stabilization and inhibition"),
    ("contact","contact","Contact feedback"),
]
GROUPS=tuple(range(245,253))
TOL=1.e-8


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write(p,rows):
    with p.open("w",encoding="utf8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def source(folder,case):
    prefix="" if folder in ("membrane_compare","p2feedback") else "primary_"
    suffix="_focal" if folder=="p2feedback" else ""
    return f"{folder}/runs/{prefix}{case}_10000_60_245{suffix}.npz"


def extract(archive,dst):
    records=[]
    start=None
    for stage,(folder,case,label) in enumerate(STAGES,1):
        src=source(folder,case)
        with np.load(archive/src,allow_pickle=False) as z:
            m=json.loads(z["meta"].item())
            if (tuple(m["groups"][:8])!=GROUPS or m["case"]!=case or
                (m["dose"],m["radius"])!=(10000,60) or m.get("quantiles",False)
                or m.get("mode","focal")!="focal"):
                raise ValueError(src)
            tip=z["tips"][:,:64]
            soma=z["soma"][:64]
            layout=(soma,tip[0].copy(),z["expr"][:64],z["caps"][:64])
            if start is None:
                start=layout
            for key,a,b in zip(("soma","tips","expression","speed"),layout,start):
                np.testing.assert_array_equal(a,b,err_msg=src+" "+key)
            if tip.shape!=(721,64,6,2) or not np.isfinite(tip).all():
                raise ValueError(src)
            delta=tip-soma[:,None]
            length=np.linalg.norm(delta,axis=-1)
            gain=length-length[:1]
            arm=gain[96].argmax(axis=1)
            own=gain[:,np.arange(64),arm]
            others=np.where(np.arange(6)==arm[:,None],-np.inf,gain).max(axis=2)
            margin=own-others
            hit=(np.linalg.norm(tip,axis=-1)<=2.).any(2)
            if "length" in z:
                d=z["length"][:,:64]
                angle=z["angle"][:,:64]
                u=delta/length[...,None]
                side=np.stack((-u[...,1],u[...,0]),axis=-1)
                base=soma[:,None]+.75*delta+1.25*u
                child=base+d[...,None]*(np.cos(angle)[...,None]*u+np.sin(angle)[...,None]*side)
                hit|=((d>0)&(np.linalg.norm(child,axis=-1)<=2.)).any(2)
            first=np.where(hit.any(axis=0),hit.argmax(axis=0),-1)
            for i in range(64):
                row=dict(stage=stage,case=case,group=GROUPS[i//8],cell=i%8+1,
                         candidate_at_8=int(arm[i]+1),first_hit_step=int(first[i]))
                for end in (10,30,60):
                    window=slice(96,12*end+1)
                    row[f"min_gain_{end}_um"]=float(own[window,i].min())
                    row[f"min_margin_{end}_um"]=float(margin[window,i].min())
                records.append(row)
            print("Verified initial conditions",src,flush=True)
    write(dst,records)


def summarize(cell_file,archive=None):
    records=read(cell_file)
    rows=[]
    expected=[(g,c) for g in GROUPS for c in range(1,9)]
    if len(records)!=len(STAGES)*64:
        raise ValueError("Incorrect cell count")
    for i,(folder,case,label) in enumerate(STAGES,1):
        subset=[r for r in records if int(r["stage"])==i and r["case"]==case]
        if [(int(r["group"]),int(r["cell"])) for r in subset]!=expected:
            raise ValueError(case)
        def count(t):
            return sum(float(r[f"min_gain_{t}_um"])>=5-TOL and
                       float(r[f"min_margin_{t}_um"])>=2-TOL for r in subset)
        times=np.array([int(r["first_hit_step"]) for r in subset])
        if times.min() < -1 or times.max()>720:
            raise ValueError(case)
        r=dict(stage=i,case=case,label=label,n=64,leaders=count(10),held30=count(30),
               held60=count(60),hit30=int(((times>=0)&(times<=360)).sum()),
               hit60=int((times>=0).sum()),rmst60=float(np.where(times<0,720,times).mean()/12),
               source=source(folder,case))
        if archive is not None:
            cohort="original" if folder=="membrane_compare" else "primary"
            ref,=[a for a in read(archive/folder/"summary.csv") if
                  a["cohort"]==cohort and a["case"]==case and a["dose"]=="10000"
                  and a["radius"]=="60" and a.get("mode","focal")=="focal"]
            for k in ("leaders","held30","held60","hit30","hit60","rmst60"):
                if k in ref:
                    np.testing.assert_allclose(r[k],float(ref[k]),atol=1.e-8,rtol=0.,
                                               err_msg=f"{case} {k}")
        print(case,*(r[k] for k in ("leaders","held30","held60","hit30","hit60")),
              round(r["rmst60"],3),flush=True)
        rows.append(r)
    return rows


def plot(rows, dest):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    mpl.rcParams.update({"font.size":8.3,"font.family":"DejaVu Sans","pdf.fonttype":42})
    dest.mkdir(parents=True,exist_ok=True)
    ink,muted,rule="#172e44","#476176","#d4dfe4"
    navy,rust,teal="#384678","#b14a19","#00765f"
    w,h=468,345.6
    fig=plt.figure(figsize=(w/72,h/72))
    def title(x,y,s,align="left",bold=False,c=ink,size=8.3):
        fig.text(x/w,1-y/h,s,ha=align,va="center",color=c,
                 fontsize=size,weight="bold" if bold else "normal")
    def line(x,x1,y,c=rule):
        fig.add_artist(Line2D([x/w,x1/w],[1-y/h]*2,transform=fig.transFigure,
                              lw=.6,color=c))
    def fill(x,y,width,height,color):
        fig.add_artist(Rectangle((x/w,1-(y+height/2)/h),width/w,height/h,
                                 transform=fig.transFigure,lw=0,color=color,zorder=-2))
    title(4,11,"Shared cohort",bold=True,size=9.2)
    title(4,26,"64 cells per model",c=muted)
    title(215,11,"Continuous lead from 8 min","center",True,navy,8.6)
    title(350,11,"First contact","center",True,teal,8.6)
    title(438,11,"Mean time","center",True,ink,8.6)
    for x,txt in zip([165,215,265,324,376,438],
                     ["to 10 min","to 30 min","to 60 min","by 30 min","by 60 min","min"]):
        title(x,26,txt,"center",c=muted,size=8.)
    line(3,465,35,muted)
    for j,r in enumerate(rows):
        y=45+j*19
        color={0:navy,12:rust,13:teal}.get(j,ink)
        if j in (0,12,13):
            fill(3,y,462,18, {0:"#f0f2f9",12:"#fff3ea",13:"#e4f5ef"}[j])
        if j in (2,5,8,12):
            line(3,465,y-9.5)
        title(5,y,r["label"],bold=j in (0,12,13),c=color)
        for k,(x,key) in enumerate(zip([165,215,265,324,376],
                                        ["leaders","held30","held60","hit30","hit60"])):
            cnt=r[key]
            fill(x-21,y,24,4,"#dce5e9")
            if cnt:
                fill(x-21,y,24*cnt/64,4,navy if k<3 else teal)
            title(x+19,y,str(cnt),"right",j in (0,12,13),color)
        title(454,y,format(r["rmst60"],".2f"),"right",j in (0,12,13),color)
    line(3,465,302,muted)
    title(4,315,"Each bar spans 0–64 cells. Only the first model assigns priority. Nonarrivals count as 60 min.",c=muted,size=8.1)
    title(4,330,"ATP release patterns are alternatives. Later stages build on release at the soma and tips.",c=muted,size=8.1)
    for ext,dpi in (("png",400),("pdf",320)):
        fig.savefig(dest/("Figure_progression."+ext),dpi=dpi,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archives",type=Path,help="Complete historical model/results directory.")
    cli.add_argument("--output",type=Path,default=HERE,help="Output directory for the CSV.")
    cli.add_argument("--figures",type=Path,help="Defaults to a sibling figures directory.")
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cells=(args.output if args.archives else HERE)/"progression_cells.csv"
    if args.archives:
        extract(args.archives,cells)
    print("Case, 8-10 lead, 8-30 lead, 8-60 lead, hit30, hit60, mean first contact capped at 60")
    rows=summarize(cells,args.archives)
    write(args.output/"progression.csv",rows)
    plot(rows,args.figures or args.output.parent/"figures")

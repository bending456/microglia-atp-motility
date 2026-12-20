"""Rebuild main figures and the paired-preparation supplement from tabulated results."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.patches import Circle
here=Path(__file__).resolve().parent
out=here/'figures'
out.mkdir(exist_ok=True)
@lru_cache(None)
def read(n):
    return pd.read_csv(here/'source_data'/(n+'.csv'))
K=['slow10','pause11','spare11']
title=['Uniform slowing','Pausing','Selective slowing']
orange,blue,green,purple='#ED681D','#247DDD','#009E83','#8246B2'
colors=[orange,blue,green]
ink='#171B20'
gray='#647585'
marks=['s','o','^']
styles=['--','-','-.']
x=np.arange(3)
doses=[1000,3000,10000]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,
    'axes.spines.right':False,'axes.linewidth':.52,'axes.edgecolor':'#565B5E','xtick.labelsize':7.35,'ytick.labelsize':7.35,
    'xtick.color':'#42474B','ytick.color':'#42474B','xtick.major.size':2.7,'ytick.major.size':2.7,
    'xtick.major.width':.5,'ytick.major.width':.5,'axes.labelsize':8.1,'axes.titleweight':'normal',
    'axes.titlesize':9.2,'axes.titlepad':5.5,'axes.labelpad':2.5,'text.color':ink,'axes.labelcolor':ink,
    'legend.fontsize':7,'legend.frameon':False,'legend.handletextpad':.45,'legend.borderaxespad':.25,
    'legend.labelspacing':.29,'legend.handlelength':1.7,'lines.linewidth':1.36,'lines.markersize':3.75,
    'legend.borderpad':.18,'xtick.major.pad':2,'ytick.major.pad':2,'lines.markersize':3.6,'axes.unicode_minus':True})
def nine(names,h=6.05,bottom=.078,ws=.39,hs=.66):
    f,a=plt.subplots(3,3,figsize=(7.15,h))
    f.subplots_adjust(left=.079,right=.983,top=.948,bottom=bottom,wspace=ws,hspace=hs)
    for i,(ax,label) in enumerate(zip(a.flat,names)):
        ax.set_title(chr(65+i)+'   '+label)
    return f,a.ravel()
def end(f,n):
    for ext in ['pdf','png']:
        f.savefig(out/f'figure_{n}.{ext}',dpi=450,facecolor='white')
    plt.close(f)
    print('Wrote',n,flush=True)
def handles():
    return [Line2D([],[],color=c,label=s,marker=m,ls=l,ms=4,lw=1.3,mfc='white',mew=.98) for c,s,m,l in zip(colors,title,marks,styles)]
def common(fig,extra=(),y=.003):
    fig.legend(handles=handles()+list(extra),loc='lower center',ncol=5,fontsize=8.0,handlelength=2.2,columnspacing=1.6,bbox_to_anchor=(.527,y))
def series(ax,i,xx,yy,label=None):
    ax.plot(xx,yy,ls=styles[i],marker=marks[i],color=colors[i],mfc='white',mew=1.,label=label)
def doses_axis(ax):
    ax.set(xticks=x,xticklabels=['1','3','10'],xlim=(-.18,2.18),xlabel='Source ATP (mM)')
def sample(k,r,d,col):
    p=read('prepared')
    vals=p[(p.key==k)&(p.radius==r)&(p.dose_uM==d)].sort_values('group')[col].to_numpy()
    assert len(vals)==8
    return vals
def points(k,t):
    a=read('geometry')
    a=a[(a.key==k)&(a.seconds==t)].sort_values(['cell','tip'])
    c=a[['soma_x','soma_y']].values[::6]
    tips=a[['tip_x','tip_y']].values.reshape(8,6,2)
    return c,tips
def map_cells(ax,k,t,background=False):
    soma,tip=points(k,t)
    color=colors[K.index(k)]
    dist=np.linalg.norm(tip,axis=-1)
    nearest=dist.argmin(1)
    ax.set(aspect='equal',xlim=(-93,93),ylim=(-93,93))
    for i,(st,ends) in enumerate(zip(soma,tip)):
        for j,b in enumerate(ends):
            strong=(nearest[i]==j)
            c=('#132E40' if strong else '#485967') if background else (color if strong else '#8B999F')
            ax.plot(*np.array([st,b]).T,lw=(1.23 if strong else .66),color=c,solid_capstyle='round',zorder=2)
            ax.plot(*b,'o',color=c,ms=(2.55 if strong else 1.65),mew=0,zorder=2)
        ax.add_patch(Circle(st,5,fc=ink if background else '#384C59',ec='white',lw=.35,zorder=3))
    ax.add_patch(Circle((0,0),2,fc='white',ec=ink,lw=.65,zorder=4))
    ax.add_patch(Circle((0,0),1,fc='#D94801',ec='none',zorder=5))
    ax.plot([-81,-61] if background else [-89,-69],[-86,-86],lw=1.5,color=ink,solid_capstyle='butt')
    ax.text(-71 if background else -79,-81,'20 µm',fontsize=7.05,ha='center',va='bottom')
    ax.axis('off')
    return (dist.min(1)<=2).sum()
def overview():
    f,a=nine(['ATP and processes','Radial exposure','ADP accumulation','Activity target','Step multiplier','Available capacity',
              'Control slices, 2019','APOE3 cells, 2024','Cell variability, 2024'],6.42,.124,ws=.43,hs=.70)
    # The spatial colour scale uses exactly the inverse-radius interpolation of the solver.
    d=read('focal_radial')
    d=d[d.dose_mM==10].sort_values('r_um')
    g=np.linspace(-93,93,601)
    rr=np.hypot(g[None,:],g[:,None])
    mask=d.r_um>=1
    A=np.interp(-1/np.maximum(1,rr),-1/d.r_um[mask],d.ATP_uM[mask])
    a[0].set_position([.038,.691,.198,.247])
    im=a[0].imshow(A,extent=(-93,93,-93,93),origin='lower',norm=LogNorm(vmin=1,vmax=10000),cmap='OrRd')
    map_cells(a[0],'pause11',600,True)
    cax=f.add_axes([.245,.72,.009,.192])
    cb=f.colorbar(im,cax=cax,ticks=[1,100,10000])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=6.9)
    cb.ax.set_title('µM',fontsize=7.3,pad=3)
    b=a[1]
    b.semilogy(d.r_um,d.ATP_uM,color=orange,label='ATP')
    b.semilogy(d.r_um,d.ADP_uM,color=blue,label='ADP')
    b.set(xlim=(0,150),xticks=[0,50,100,150],xlabel='Distance (µm)',ylabel='Concentration (µM)',ylim=(.6,20000),yticks=[1,100,10000])
    b.legend(loc='upper right')
    t=read('focal_time')
    for distance,ls in [(40,'-'),(60,'--')]:
        z=t[(t.r_um==distance)&(t.dose_mM==10)&(t.end_s<=60)]
        a[2].plot((z.start_s+z.end_s)/2,z.ADP_uM,color=blue,marker='o' if distance==40 else 's',ms=2.6,ls=ls,label=f'{distance} µm')
    a[2].set(xlim=(0,60),ylim=(0,14),xlabel='Time (s)',ylabel='ADP (µM)',xticks=[0,20,40,60])
    a[2].legend(loc='lower right')
    A=np.linspace(0,150,200)
    q=A**2/(A**2+28**2)
    u=A**2/(A**2+50**2)
    b=a[3]
    b.plot(A,.90+.10*u,c=purple,label='Rising')
    b.plot(A,.57+0*q,c=ink,ls=':',label='Both slowing rules')
    b.plot(A,.57-.33*q,c=blue,label='Pausing')
    b.set(ylabel='On probability',ylim=(0,1.065),yticks=[0,.25,.5,.75,1.])
    for ix,y,label,c in [(30,.78,'Rising',purple),(21,.62,'Both slowing rules',ink),(68,.115,'Pausing',blue)]:b.text(ix,y,label,c=c,fontsize=7.15)
    b=a[4]
    b.plot(A,np.ones_like(A),color=ink,ls=':')
    b.plot(A,1-.38*q,color=orange,ls='--')
    b.plot(A,1-.33/.57*q,color=green,ls='-.')
    b.set(ylabel='Step fraction',ylim=(.21,1.17),yticks=[.25,.5,.75,1])
    for ix,y,label,c in [(12,1.045,'Unscaled',ink),(72,.718,'Uniform',orange),(13,.29,'Selective, other tips',green)]:b.text(ix,y,label,c=c,fontsize=7.05)
    b=a[5]
    b.plot(A,.36+.64*u,c=purple,label='Leader')
    b.plot(A,.19+.81*u,c=purple,ls='--',label='Other tips')
    b.legend(loc='lower right')
    b.set(ylabel='Fraction of ceiling',ylim=(0,1.03),yticks=[0,.25,.5,.75,1.])
    for ax in a[3:6]:
        ax.set(xlabel='Somatic ATP (µM)',xlim=(0,150),xticks=[0,50,100,150])
    sp=read('speeds')
    for j,name in enumerate(['rise','pause']):
        b=a[6+j]
        p=sp[sp.family==name].sort_values('dose')
        assert len(p)==3
        b.errorbar(x-.095,p.target,yerr=p['sem'],color=ink,fmt='D',ms=3.3,capsize=1.9,lw=.85)
        doses_axis(b)
        b.set_ylabel('Speed (µm/min)')
        if j==0:
            b.plot(x,p.prediction,c=purple,marker='o',mfc='white',label='To arrival')
            b.plot(x+.075,p.movie,c=gray,marker='s',ls=':',mfc='white',label='Full movie')
            b.set(ylim=(.6,6.2),yticks=[1,2,3,4,5,6])
            b.legend(loc='upper left',fontsize=6.8)
        else:
            for i,k in enumerate(K):
                series(b,i,x+.065*i,[sample(k,40,d,'path').mean() for d in doses])
            b.set(ylim=(.79,1.75),yticks=[.9,1.1,1.3,1.5,1.7])
    b=a[8]
    z=read('dispersion')
    b.plot(x,z[z.key==K[0]].sort_values('dose').ref_sd,marker='D',ms=3.3,color=ink,lw=1)
    for i,k in enumerate(K): series(b,i,x,z[z.key==k].sort_values('dose').model_sd)
    b.set(ylabel='Speed SD (µm/min)',ylim=(.16,.47),yticks=[.2,.3,.4])
    doses_axis(b)
    b.set_xticks(x,['1','3*','10'])
    common(f,[Line2D([],[],marker='D',ms=4,color=ink,ls='none',label='Article')])
    end(f,1)
def spatial():
    tm=read('time_courses')
    f=plt.figure(figsize=(7.15,6.46))
    for i,k in enumerate(K):
        left=.059+.321*i
        for row,t in enumerate([600,1500]):
            low=.667-.316*row
            b=f.add_axes([left,low,.248,.265])
            n=map_cells(b,k,t)
            b.set_title(chr(65+3*row+i)+'   '+title[i]+('' if row else ''),color=ink,pad=2)
            if row:b.text(0,-102,f'{n} of 8 cells in contact',ha='center',va='top',fontsize=7.85)
        b=f.add_axes([left+.017,.08,.246,.175])
        b.set_title(chr(71+i)+'   '+title[i],pad=4)
        d=tm[tm.key==k].pivot(index='seconds',columns='group',values='cells')
        assert d.shape==(361,8)
        b.fill_between(d.index/60,d.min(axis=1),d.max(axis=1),color=colors[i],alpha=.20,lw=0,step='post')
        b.step(d.index/60,d.mean(axis=1),where='post',color=colors[i],lw=1.45)
        b.set(xlim=(0,30),xticks=[0,10,20,30],ylim=(-.18,8.28),yticks=[0,2,4,6,8],xlabel='Time (min)')
        if i==0:b.set_ylabel('Cells in contact')
    for y,s in [(.8,'10 min'),(.48,'25 min')]:
        f.text(.024,y,s,rotation=90,va='center',ha='center',fontsize=9.5)
    end(f,2)
def comparisons():
    f,a=nine(['All tips, path speed','All tips, advance','Nearest tip, advance',*title,'Late contact','Responder speed','Joint by 30 min'],6.11,.123,ws=.397,hs=.69)
    for j,field,ylab in [(0,'path10','Speed (µm/min)'),(1,'all_advance','Advance (µm)'),(2,'nearest_advance','Advance (µm)'),(6,'late_cells','Cells in contact')]:
        b=a[j]
        y=np.stack([sample(k,60,10000,field) for k in K])
        b.plot(x,y,lw=.74,color='#a0a9b4')
        for i in x:
            b.scatter([i]*8,y[i],s=14,marker=marks[i],color=colors[i],edgecolor='white',linewidth=.33,zorder=3)
            b.plot([i-.17,i+.17],[y[i].mean()]*2,lw=1.8,color=ink,zorder=4)
        b.set(xticks=x,xticklabels=['Uniform','Pause','Selective'],xlim=(-.35,2.35),ylabel=ylab)
        b.tick_params(axis='x',labelsize=7)
        b.margins(y=.115)
        b.yaxis.set_major_locator(MaxNLocator(4))
        if j==6:b.set(ylim=(-.1,8.3),yticks=[0,2,4,6,8])
    df=read('convergence')
    cmap=LinearSegmentedColormap.from_list('sequential',['#fff7ed','#ffc286','#c84211','#762005'])
    for i,k in enumerate(K):
        b=a[3+i]
        z=df[df.key==k].groupby(['radius','dose_uM']).simultaneous.sum().unstack()
        b.imshow(z,cmap=cmap,vmin=0,vmax=8,aspect='auto',interpolation='nearest')
        for (row,col),n in np.ndenumerate(z.values):
            b.text(col,row,f'{n}/8',color='white' if n>=6 else ink,ha='center',va='center',fontsize=9)
        for n in [.5,1.5]:
            b.axhline(n,c='white',lw=.82);b.axvline(n,c='white',lw=.82)
        b.set(xticks=x,xticklabels=['1','3','10'],yticks=x,yticklabels=['25','40','60'],xlabel='Source ATP (mM)',ylabel='Start (µm)')
        b.tick_params(length=0)
    for i,field in enumerate(['path','simultaneous']):
        b=a[7+i]
        b.set(ylim=(-.5,1.5),yticks=[1,0],yticklabels=['38%','58%'])
        if i:b.set(xlim=(-.75,8.28),xticks=[0,2,4,6,8],xlabel='Preparations (of 8)')
        else:b.set(xlim=(.67,1.122),xticks=[.7,.8,.9,1.,1.1],xlabel='Speed (µm/min)')
        for j,ks in enumerate([['slow10','spare10'],['slow11','spare11']]):
            yy=1-j
            xx=[getattr(sample(k,60,10000,field),'sum' if i else 'mean')() for k in ks]
            b.plot(xx,[yy,yy],lw=1.25,color='#9BA3A6')
            for m,v in zip([0,2],xx):
                b.scatter(v,yy,color=colors[m],s=23,marker=marks[m],zorder=3)
                b.text(v,yy+.18,f'{int(v)}/8' if i else f'{v:.3f}',ha='center',va='bottom',fontsize=7.15)
    common(f)
    end(f,3)

def intervals():
    f,a=nine([*title,'Active speed','Low motion','Speed variability','Nearest tip','Other five tips','Nearest / other tips'],6.16,.122,ws=.411,hs=.675)
    df=read('interval_cdf')
    for i,k in enumerate(K):
        b=a[i]
        for d,ls,col in [(1000,':',ink),(10000,'-',colors[i])]:
            y=df[(df.key==k)&(df.dose_uM==d)].groupby('threshold_um_min').fraction.mean()
            b.plot(y.index,y.values,c=col,ls=ls,label=f'{d//1000} mM',lw=1.5)
        b.axvline(.5,color='#687983',ls='--',lw=.66)
        b.set(xlabel='Speed (µm/min)',ylabel='Cumulative fraction',xlim=(-.08,6.1),ylim=(0,1.04),xticks=[0,2,4,6],yticks=[0,.25,.5,.75,1])
        b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        b.legend(loc='lower right')
    for b,col,ylab in zip(a[3:],['active50','slow50','cv','nearest_speed','other_speed','ratio'],
            ['Speed (µm/min)','Time fraction','Coefficient of variation','Speed (µm/min)','Speed (µm/min)','Speed ratio']):
        for i,k in enumerate(K):
            s=np.stack([sample(k,40,d,col) for d in doses])
            b.fill_between(x,s.min(1),s.max(1),color=colors[i],lw=0,alpha=.13)
            series(b,i,x,s.mean(1))
        b.set_ylabel(ylab)
        doses_axis(b)
        b.margins(y=.095)
        b.yaxis.set_major_locator(MaxNLocator(4))
        if col=='slow50':b.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    common(f)
    end(f,4)

def wall():
    f,a=nine(['Cells at 3 h','Somatic exposure','Reversal criterion',*title,*title],6.3,.101,ws=.438,hs=.766)
    wc=read('wall_cells')
    b=a[0]
    zz=wc[wc.group==8]
    for c in read('wall_obstacles').itertuples():
        b.add_patch(Circle((c.x_um,c.y_um),c.radius_um,fc='#d8dee3',ec='#aab3bd',lw=.3,zorder=0))
    for r in read('wall_tips').itertuples():b.plot([r.x_um,r.tip_x_um],[r.y_um,r.tip_y_um],lw=.56,color='#394D5A')
    for p,col in zip(['S','R','A'],[blue,'#E69F00','#CE487C']):
        w=zz[zz.phenotype==p]
        b.scatter(w.x_um,w.y_um,clip_on=False,marker='o',color=col,s=9,edgecolor=ink,linewidth=.28,zorder=3,label=p)
    b.axvline(0,color='#b52a16',lw=3.5)
    b.set(aspect='equal',xlim=(0,600),ylim=(0,400),xticks=[0,200,400,600],yticks=[0,200,400],xlabel='x (µm)',ylabel='y (µm)')
    b.legend(ncol=3,loc='upper center',columnspacing=.55,handlelength=1,bbox_to_anchor=(.5,-.37))
    b=a[1]
    for col,c,lab,m in [('atp_uM',orange,'ATP','s'),('adp_uM',blue,'ADP','o'),('ado_uM',purple,'Adenosine','^')]:
        b.scatter(zz.x_um,zz[col],color=c,s=7.0,marker=m,alpha=.86,label=lab,lw=0)
    b.set(yscale='log',xticks=[0,200,400,600],xlim=(0,600),xlabel='Final x (µm)',ylabel='Concentration (µM)',yticks=[1,1e-4,1e-8,1e-12],ylim=(1e-12,10))
    b.legend(loc='lower left',fontsize=6.65,handlelength=.9)
    wall=read('wall')
    motion=read('wall_motion')
    b=a[2]
    for i,motor in enumerate(['slow10','settle','spare11']):
        s=wall[wall.motor==motor]
        rev=(s.intact_um>0)&(s.block_um<0)
        threshold=np.arange(0,61,1)
        n=np.array([((s.intact_um>v)&(s.block_um< -v)).sum() for v in threshold])
        b.step(threshold,n,where='post',color=colors[i],ls=styles[i],lw=1.43)
        b.plot([0,20,40],n[[0,20,40]],marker=marks[i],ms=3.6,color=colors[i],ls='none',mfc='white')
        u=a[3+i]
        for arm,col,style,lab in [('intact',blue,'-','A2A intact'),('block',orange,'--','Zero A2A')]:
            h=motion[(motion.motor==motor)&(motion.arm==arm)].pivot(index='minutes',columns='group',values='dx_um')
            u.fill_between(h.index,h[['8','9']].min(axis=1),h[['8','9']].max(axis=1),color=col,alpha=.14,lw=0)
            u.plot(h.index,h['all'],c=col,ls=style,label=lab)
        u.axhline(0,color='#78838e',lw=.5)
        u.set(xlim=(0,180),ylim=(-25,47),yticks=[-20,0,20,40],xticks=[0,60,120,180],xlabel='Time (min)',ylabel='Displacement (µm)')
        if i==0:u.legend(loc='center right',bbox_to_anchor=(1,.59),fontsize=6.8)
        v=a[6+i]
        v.axhline(0,color='#65747e',lw=.62)
        v.axvline(0,color='#65747e',lw=.62)
        for m,col in [(~rev,'#9CA8B0'),(rev,colors[i])]:
            v.scatter(s.block_um[m],s.intact_um[m],s=12,color=col,edgecolor='white',linewidth=.3,zorder=2)
        v.scatter(s.block_um.mean(),s.intact_um.mean(),s=27,marker='D',facecolor=ink,edgecolor='white',lw=.65,zorder=3)
        v.set(xlim=(-150,145),ylim=(-110,210),xticks=[-100,0,100],yticks=[-100,0,100,200],xlabel='Zero A2A (µm)',ylabel='Intact (µm)')
        v.text(.96,.955,f'{rev.sum()}/80',ha='right',va='top',transform=v.transAxes,fontsize=8.2)
    b.set(xlim=(-1,60),xticks=[0,20,40,60],ylim=(0,27),yticks=[0,8,16,24],xlabel='Cutoff each way (µm)',ylabel='Reversals (of 80)')
    b.legend(handles=handles(),loc='upper right',fontsize=6.5,handlelength=1.45)
    end(f,5)
if __name__=='__main__':
    import sys
    for i,fn in enumerate([overview,spatial,comparisons,intervals,wall],1):
        if len(sys.argv)==1 or str(i) in sys.argv[1:]:fn()

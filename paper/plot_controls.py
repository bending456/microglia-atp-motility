"""Figures 7, 8 and S13-14. Use paired preparation records, not cell replicates."""
from figures import read, nine, end, K, title, colors, marks, ink, gray, purple, blue, green, orange, Line2D
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

D=[25,40,50,55,60]
fam=['slow','pause','spare']
pair=[('on','#105E98','o','-','Priority on'),('off','#CE5312','s','--','Priority off')]
four=[('signal','#105E98','o','-','Signal'),('nearest','#019076','^','--','Initial nearest'),
      ('random','#8F53AA','D',':','Random'),('off','#CD5913','s','-.','Off')]
cm=LinearSegmentedColormap.from_list('count',['#F1F6FA','#A3D6E7','#145987'])

def style(ax):
    ax.grid(axis='y',color='#E0E6EC',lw=.45)
    ax.set_axisbelow(True)
def key(fig,lines,other=()):
    items=[Line2D([],[],color=c,marker=m,ls=ls,label=name,ms=4,mfc='white',lw=1.25) for _,c,m,ls,name in lines]
    fig.legend(handles=items+list(other),ncol=5,loc='lower center',bbox_to_anchor=(.53,.008),fontsize=8,handlelength=2.2,columnspacing=1.6)
def line(ax,x,y,item,i):
    _,c,m,ls,_=item
    ax.plot(x,y,color=c,marker=m,ls=ls,lw=1.5 if i==0 else 1.25,ms=4.6 if i==0 else 3.25,mfc='white' if i!=1 else c,mew=.9,clip_on=False)
def dist(ax):
    ax.set_xticks(D);ax.set_xlim(22,63);ax.set_xlabel('Starting distance (µm)')
def table(ax,h,tags):
    h=np.array(h)
    ax.imshow(h,cmap=cm,vmin=0,vmax=8,aspect='auto',interpolation='nearest')
    for (r,c),v in np.ndenumerate(h):
        ax.text(c,r,str(int(v)),ha='center',va='center',fontsize=8,color='white' if v>=6 else ink)
    for y in np.arange(.5,len(h)-.5):ax.axhline(y,lw=1.1,color='white')
    ax.set_xticks(range(5),D)
    ax.set_yticks(range(len(tags)),tags,fontsize=6.8)
    ax.set_xlabel('Starting distance (µm)')
    ax.tick_params(length=0)
    for spine in ax.spines.values():spine.set_visible(False)
def cases(df,f,m):
    if m=='off' and f=='spare':f='slow'
    return df[(df.family==f)&(df['mode']==m)]
def one_hour(ax,j,ys,lines):
    for i,item in enumerate(lines):
        line(ax,D,ys[i].rmst60,item,i)
    ax.set(ylim=(0,62),yticks=[0,15,30,45,60])
    if not j:ax.set_ylabel('Restricted mean (min)')
    dist(ax);style(ax)
def refit():
    z=read('refit_summary');z=z[z.dose==10000]
    s=read('refit_speed');s=s[s.radius==40]
    f,a=nine(title+['First contact']*3+['Joint by 60 min']*3,h=6.55,bottom=.125,ws=.42,hs=.69)
    for j,motor in enumerate(fam):
        ax=a[j]; x=np.arange(3)
        ax.errorbar(x-.075,[1.54,1.22,.97],yerr=[.12,.10,.06],color=ink,fmt='D',ms=3.2,lw=1,capsize=2)
        ys=[]
        for i,item in enumerate(pair):
            m=item[0]
            dat=cases(s,motor,m).iloc[0]
            line(ax,x+.075*i,[dat.v1,dat.v3,dat.v10],item,i)
            ys.append(cases(z,motor,m).set_index('radius').loc[D])
        ax.set(ylim=(.78,1.76),yticks=[.8,1.,1.2,1.4,1.6],xticks=x,xticklabels=['1','3','10'],xlim=(-.26,2.26),xlabel='Source ATP (mM)')
        if not j:ax.set_ylabel('Speed (µm/min)')
        style(ax)
        one_hour(a[3+j],j,ys,pair)
        table(a[6+j],[r.joint60 for r in ys],['On','Off'])
    key(f,pair,[Line2D([],[],color=ink,ls='none',marker='D',label='2024 mean ± SEM')])
    end(f,7)
def budget():
    z=read('budget_summary')
    f,a=nine(title+['First contact']*3+['Joint by 60 min']*3,h=6.6,bottom=.125,ws=.49,hs=.7)
    for j,k in enumerate(K):
        ys=[z[(z.key==k)&(z['mode']==m[0])].set_index('radius').loc[D] for m in four]
        ax=a[j]
        # 60 um: horizontal pairs with identical total paths within a motor.
        for i,lineinfo in enumerate(four):
            _,c,mark,ls,_=lineinfo
            w=ys[i].loc[60]
            ax.barh(3-i,w.advance,color=c,height=.61)
            ax.text(w.advance+.36,3-i,f'{w.advance:.1f}',ha='left',va='center',fontsize=6.9)
        ax.set(xlim=(0,18.5),xticks=[0,5,10,15],xlabel='10 min advance (µm)',ylim=(-.6,3.6))
        ax.set_yticks([3,2,1,0],['Signal','Initial','Random','Off'],fontsize=6.9)
        ax.tick_params(axis='y',length=0)
        one_hour(a[j+3],j,ys,four)
        table(a[6+j],[y.joint60 for y in ys],['Signal','Initial','Random','Off'])
    key(f,four)
    end(f,8)

def paired(ax,mat,labels,color):
    for row in np.asarray(mat):
        ax.plot([0,1],row,color='#A1B1C0',lw=.7,marker='o',ms=2.3,alpha=.86)
    ax.plot([0,1],np.asarray(mat).mean(0),color=color,lw=1.7,marker='s',ms=4.4,mec='white',mew=.5)
    ax.set(xlim=(-.28,1.28),xticks=[0,1],xticklabels=labels)
    style(ax)
def dose():
    d=read('dose_by_preparation'); d=d[d.arm=='on']
    u=read('priority60_preparations')
    u=u[(u['mode']=='on')&(u.dose==10000)&(u.radius==60)&(u.key.isin(['spare10','spare11']))]
    f,a=nine(title+['Leader share']*3+['All-tip speed','Cell arrival','Joint arrival'],h=6.5,ws=.43,hs=.71,bottom=.085)
    for j,k in enumerate(K):
        for i,(col,lab,lim,scale) in enumerate([('speed20','Speed (µm/min)',(.84,1.76),1),('leader_share','Share of path (%)',(20,47),100)]):
            ax=a[3*i+j]
            w=d[d.key==k].pivot(index='group',columns='dose',values=col)[[1000,10000]]
            paired(ax,w*scale,['1','10'],colors[j])
            if not j:ax.set_ylabel(lab)
            ax.set_xlabel('Source ATP (mM)')
            ax.set_ylim(*lim)
            assert (w.values.min()*scale>=lim[0] and w.values.max()*scale<=lim[1])
    for j,(col,lab) in enumerate([('early','Speed (µm/min)'),('rmst60','Mean time (min)'),('first_joint','First time (min)')]):
        ax=a[j+6]
        w=u.pivot(index='group',columns='key',values=col)[['spare10','spare11']]
        assert w.shape==(8,2) and w.notna().all().all()
        paired(ax,w,['38%','57.9%'],green)
        ax.set_xlabel('Max. shortening');ax.set_ylabel(lab)
    end(f,'S13')

def checks():
    # Signed residuals use the article values as the reference at both starts.
    speed=read('refit_speed')
    orig=read('refit_summary')
    fresh=read('refit_fresh')
    sens=read('budget_sensitivity')
    f,a=nine(title+['Additional seeds']*3+['Paired release']*3,h=6.7,bottom=.129,ws=.48,hs=.76)
    for j,(motor,k) in enumerate(zip(fam,K)):
        ax=a[j]; xx=np.arange(3)
        ax.axhline(0,color=gray,lw=.65)
        for i,item in enumerate(pair):
            w=cases(speed,motor,item[0]).set_index('radius')
            for r in (40,60):
                y=w.loc[r,['v1','v3','v10']].astype(float).values-[1.54,1.22,.97]
                ax.plot(xx,y,color=item[1],marker=item[2],ls='-' if r==40 else ':',ms=3.8,mfc='white' if r==60 else item[1])
        ax.set(xticks=xx,xticklabels=['1','3','10'],xlabel='Source ATP (mM)',xlim=(-.20,2.2))
        if not j:ax.set_ylabel('Error (µm/min)')
        style(ax)
        ax=a[j+3]
        for i,item in enumerate(pair):
            w=cases(orig[(orig.radius==60)&(orig.dose==10000)],motor,item[0]).iloc[0]
            v=cases(fresh,motor,item[0]).iloc[0]
            ax.bar(np.arange(2)+(-.17 if not i else .17),[w.rmst60,v.rmst60],width=.32,color=item[1])
        ax.set(xticks=[0,1],xticklabels=['245–252','253–260'],xlabel='Simulation groups',ylim=(0,62),yticks=[0,15,30,45,60])
        if not j:ax.set_ylabel('Restricted mean (min)')
        style(ax)
        ax=a[j+6]; y=sens[sens.key==k].set_index('mode').loc[['nearest','random','off']]
        ax.axvline(0,color=gray,lw=.65)
        for i,q in enumerate(y.delta_rmst):
            c=four[i+1][1]
            ax.barh(2-i,q,color=c,height=.54)
            ax.text(max(0,q)+.65,2-i,f'{q:+.1f}' if abs(q)>.05 else '0.0',color=ink,va='center',fontsize=7.)
        ax.set_yticks([2,1,0],['Initial','Random','Off'],fontsize=7.)
        ax.set_xlabel('Delay vs signal (min)')
        ax.set_ylim(-.57,2.57)
    lo=min(ax.get_ylim()[0] for ax in a[:3]);hi=max(ax.get_ylim()[1] for ax in a[:3])
    for ax in a[:3]:ax.set_ylim(lo-.015,hi+.015)
    for ax in a[6:]:ax.set_xlim(min(sens.delta_rmst.min()-1,-1.5),max(sens.delta_rmst.max()+9,20))
    legend=[Line2D([],[],marker=mark,color=c,ls='-' if r==40 else ':',label=f'{r} µm, {m}',mfc=c if r==40 else 'white') for m,c,mark,_,_ in pair for r in [40,60]]
    key(f,[],legend)
    end(f,'S14')

if __name__=='__main__':
    import sys
    for i,fn in zip(['7','8','S13','S14'],[refit,budget,dose,checks]):
        if len(sys.argv)<2 or i in sys.argv:fn()


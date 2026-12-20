"""Cell-level contact histories and transfer results."""
from figures import *
from matplotlib.patches import Patch
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
def raster():
    near=read('nearest')
    for i,k in enumerate(K):
        names=[f'Preparation {g}' for g in range(245,253)]+['Cells ever in contact']
        f,a=nine(names,6.04,.171,.37,.63)
        cmap=LinearSegmentedColormap.from_list('distance',['#9E3010','#F69C41','#FFDBA4','#FFF8ED'])
        reached=[]
        for ix,g in enumerate(range(245,253)):
            b=a[ix]
            z=near[(near.key==k)&(near.group==g)].sort_values('seconds')
            xy=z.iloc[:,3:].to_numpy().T
            assert xy.shape==(8,361)
            hit=xy<=2
            reached.append(np.maximum.accumulate(hit,axis=1).sum(0))
            rgb=cmap(np.clip((xy-2)/48,0,1))
            rgb[hit]=[.07,.20,.34,1]
            b.imshow(rgb,origin='lower',extent=[-1/24,30+1/24,.5,8.5],aspect='auto',interpolation='nearest',rasterized=True)
            b.set(yticks=[1,2,3,4,5,6,7,8],xticks=[0,10,20,30],xlabel='Time (min)',ylabel='Cell')
            b.tick_params(axis='y',labelsize=6.55)
            for j in np.arange(1.5,8,1.): b.axhline(j,color='white',lw=.43)
        t=np.arange(361)/12
        b=a[-1]
        for line in reached:b.step(t,line,where='post',color='#aab5bf',lw=.77)
        b.step(t,np.mean(reached,axis=0),where='post',color=colors[i],lw=1.58)
        b.set(ylim=(-.2,8.22),xlim=(0,30),yticks=[0,2,4,6,8],xticks=[0,10,20,30],xlabel='Time (min)',ylabel='Cumulative count')
        cb=f.colorbar(ScalarMappable(norm=Normalize(2,50),cmap=cmap),cax=f.add_axes([.46,.076,.434,.016]),
                      orientation='horizontal',ticks=[2,10,20,30,40,50])
        cb.set_label('Nearest tip to source (µm)',fontsize=7.9)
        cb.ax.set_xticklabels(['2','10','20','30','40','≥50'])
        f.legend(handles=[Patch(facecolor='#123357',label='Contact (≤2 µm)'),Line2D([],[],color=colors[i],label=title[i]+' mean')],
                 loc='center left',bbox_to_anchor=(.064,.066),fontsize=8,handlelength=1.4)
        end(f,'S'+str(i+3))
def external():
    f,a=nine(['3 mM, path speed','10 mM, inward speed','Tracking interval','Distance to pipette','Rate definition','Early advance','Gap at 20 min','Gap at 30 min','Remaining distance'],6.14,.128,.43,.70)
    p=read('transfer_pagani');d=read('transfer_davalos');s=read('transfer_stress');bench=read('transfer_comparisons')
    for b in a:
        b.set_xlabel('Start distance (µm)')
        b.set_xticks([25,30,40,50,60]);b.set_xlim(23,62)
    for j,(df,y,lines) in enumerate([(p,'path',['inward','all']),(d,'inward',['arrival30','movie30']),(d,'inward',['arrival30','arrival60'])]):
        b=a[j]
        for m,(obs,lab) in enumerate(zip(lines,['30 s','60 s'] if j==2 else ['To arrival','Full movie'])):
            z=df[df.observer==obs]
            b.plot(z.radius,z[y],c=[blue,orange][m],ls=['-','--'][m],marker=['o','s'][m],ms=3.1,label=lab)
        if j<2:
            b.axhline(bench.iloc[j].published_um_min,c=ink,ls=':',lw=1.18)
        b.set(ylabel='Speed (µm/min)',ylim=(0,6.75 if j else 5.4))
        b.legend(loc='upper right',fontsize=6.8,ncol=1)
    b=a[3]
    z=p[p.observer=='all']
    for code,lab,c,marker in zip(['v5','v10','v20','v30'],['5–10','10–20','20–30','30–40'],[blue,orange,green,purple],['o','s','^','D']):
        b.plot(z.radius,z[code],color=c,label=lab,ms=2.7,marker=marker)
    b.set(ylabel='Step speed (µm/min)',ylim=(0,8.1))
    b.legend(loc='upper right',ncol=2,columnspacing=.55,fontsize=6.42)
    b=a[4]
    z=d[d.observer=='arrival30']
    for col,lab,c,m in [('path','Path',blue,'o'),('inward','Inward',orange,'s'),('axial','Axial',green,'^')]:
        b.plot(z.radius,z[col],c=c,marker=m,ms=3.1,label=lab)
    b.set(ylabel='Speed (µm/min)',ylim=(0,8.2))
    b.legend(loc='upper right',fontsize=6.7)
    for j,(col,label) in enumerate(zip(['gain_1min','gap_20min','gap_30min','fraction_left'],
                          ['First minute (µm)','Distance (µm)','Distance (µm)','Fraction of initial gap'])):
        b=a[j+5]
        for dose,c,m,ls in [(10,blue,'o','-'),(100,purple,'s','--')]:
            z=s[s.dose_mM==dose]
            b.plot(z.radius,z[col],ls=ls,marker=m,ms=3,color=c,label=f'{dose} mM')
        b.set_ylabel(label)
        if j==3:b.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
        if j>0:b.set_ylim(bottom=0)
        if j==0:b.legend(loc='lower left',fontsize=6.8)
    f.legend(handles=[Line2D([],[],ls=':',c=ink,label='Article mean (A, B)'),Line2D([],[],marker='o',c=blue,label='10 mM (F–I)'),
               Line2D([],[],marker='s',ls='--',c=purple,label='100 mM (F–I)')],ncol=3,loc='lower center',fontsize=8.1,bbox_to_anchor=(.51,.005))
    end(f,'S7')
if __name__=='__main__':
    import sys
    if 'transfer' not in sys.argv:raster()
    external()

"""Plot ramification, release and autocorrelation from archived summaries."""
import csv
import numpy as np
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
R=D.parents[2]/'model'/'results'
P=D.parent/'figures'
P.mkdir(exist_ok=True)
def rows(p):
    with p.open(encoding='utf-8-sig') as f: return list(csv.DictReader(f))
ink='#172e44'; mid='#476176'; line='#d4dfe4';teal='#00765f';rust='#b14a19';navy='#384678'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'font.weight':'normal','axes.titlesize':9.1,
    'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':mid,
    'axes.axisbelow':True,'text.color':ink,'axes.labelcolor':ink,'xtick.color':mid,'ytick.color':mid,
    'axes.titlecolor':ink,'legend.frameon':False,'legend.fontsize':7.2,'axes.linewidth':.6,'pdf.fonttype':42,
    'xtick.labelsize':7.4,'ytick.labelsize':7.4})
fig,axs=plt.subplots(2,2,figsize=(6.5,4.8))
fig.subplots_adjust(left=.092,bottom=.113,top=.927,right=.985,wspace=.35,hspace=.62)
a,b,c,d=axs.flat
for ax,name in zip((a,b,c,d),['A   Secondary branching','B   Source of added nucleotides','C   P2Y12 signal persistence','D   ATP released by primary tips']):
    ax.set_title(name,loc='left',pad=6)
    ax.grid(axis='y',lw=.48,color=line)
for dose,field,color,ls,lab in [(10000,'total',teal,'-','All tips'),(10000,'visible',navy,'--','Daughters ≥2 µm'),
                              (0,'total',rust,':','Zero ATP')]:
    data=[r for r in rows(D/'ramification.csv') if int(r['dose'])==dose]
    a.plot([float(r['seconds'])/60 for r in data],[float(r[field]) for r in data],c=color,lw=1.1,ls=ls,label=lab)
a.set(xlim=(0,60),ylim=(5.8,9.6),yticks=[6,7,8,9],xticks=[0,15,30,45,60],xlabel='Time (min)',ylabel='Mean tips per cell')
a.legend(loc='upper right',handlelength=1.5,labelspacing=.17,borderaxespad=.2)
row,=[r for r in rows(R/'autocrine'/'contributions.csv') if r['case']=='mixed' and r['cohort']=='primary' and r['start_s']=='0' and r['stop_s']=='60']
for i,(mo,c0) in enumerate([('atp',navy),('adp',teal)]):
    vals=[float(row[mo+'_from_'+h+'_nM']) for h in ('same','others','soma')]
    b.bar(np.arange(3)+(i-.5)*.34,100*np.array(vals)/sum(vals),.34,color=c0,label=mo.upper())
b.set(xticks=[0,1,2],xticklabels=['Same tip','Other tips','Soma'],ylabel='Share added (%)',ylim=(0,100),xlabel='Origin within the cell')
b.legend(ncol=2,loc='upper right',handlelength=1,columnspacing=.8)
for tag,ls,c0 in [('branch','-',navy),('mixed','--',rust)]:
    for center,shape in [('cell_arms','o'),('arm_time','s')]:
        r=[r for r in rows(R/'autocrine'/'memory.csv') if r['stage']=='primary' and r['signal']=='occ' and r['case']==tag and r['centering']==center]
        c.plot([int(v['lag_s']) for v in r],[float(v['mean_r']) for v in r],c=c0,ls=ls,marker=shape,
            lw=1.4,ms=4.2 if tag=='branch' else 2.4,label=('Off' if tag=='branch' else 'Mixed') if center=='arm_time' else None)
c.set(xlim=(0,125),ylim=(-.04,1.06),xticks=[5,30,60,120],yticks=[0,.25,.5,.75,1],xlabel='Lag (s)',ylabel='Mean correlation')
c.text(118,.81,'Across arms',ha='right',fontsize=7.1)
c.text(118,.21,'Within arms',ha='right',fontsize=7.1)
c.legend(loc='center right',ncol=2,handlelength=1.65,columnspacing=.8)
for case,col,ls,shape,lab in [('arm',navy,':','o','Shared'),('neutral',rust,'--','s','Neutral'),('vesicle',teal,'-','^','Recruited')]:
    data=[r for r in rows(R/'vesicle'/'distribution.csv') if r['cohort']=='primary' and r['case']==case and r['measure']=='released' and r['seconds']=='600']
    x=[int(r['rank_from_source']) for r in data]
    y=[100*float(r['primary_share']) for r in data]
    assert len(x)==6 and abs(sum(y)-100)<1.e-5
    print(case,y[0],y[-1])
    d.plot(x,y,marker=shape,ms=3.4,ls=ls,lw=1.35,color=col,label=lab)
d.set(xlim=(.8,6.2),ylim=(0,33),xticks=range(1,7),yticks=[0,10,20,30],ylabel='Released share (%)',xlabel='Initial distance rank (1 = nearest)')
d.legend(loc='upper right',handlelength=1.6,labelspacing=.18,borderaxespad=.15)
for fmt in ('png','pdf'):
    fig.savefig(P/('Figure_branch.'+fmt),dpi=400)
plt.close(fig)

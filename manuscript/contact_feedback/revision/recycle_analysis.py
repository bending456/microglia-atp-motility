"""Compare four receptor return conditions on paired preparations.
Inputs can be the small published tables or results from recycle.py.
"""
from pathlib import Path
import argparse,csv,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experimental_comparison'))
from joint import limits, save

def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as file:return list(csv.DictReader(file))
def tag(r):
    return (int(r["group"]),int(r["cell"]))
def analyse(folder,dest,check=True):
    obs=rows(folder/'recycling_cells.csv')
    audit=rows(folder/'recycling_audit.csv')
    assert len(audit)==12 and len(obs)==1024
    assert max(float(r['mass_error']) for r in audit)<1.e-8
    for c in ('first','second','short'):
        assert len(set(r['start_sha256'] for r in audit if r['cohort']==c))==1
    count=24
    draws=np.random.default_rng(20261221).multinomial(count,np.full(count,1/count),size=20000)
    summary=[]
    effects=[]
    regimes={}
    for dose,n in [(10000,192),(3000,64)]:
        data={}
        ix=None
        for mode in ['rest','half','local','off']:
            records=sorted([r for r in obs if int(r['dose_um'])==dose and r['mode']==mode],key=tag)
            tags=[tag(r) for r in records]
            if ix is None: ix=tags
            assert tags==ix and len(records)==len(set(tags))==n and sorted(set(i[1] for i in tags))==list(range(1,9))
            ar={k:np.array([float(r[k]) for r in records]) for k in records[0] if k!='mode'}
            assert np.all(ar['group'].reshape(-1,8)==ar['group'][::8,None])
            for time in ('10','60'):
                np.testing.assert_allclose(ar['area'+time]*ar['density'+time],ar['amount'+time],rtol=1e-12)
                assert np.all((ar['responsive'+time]>=0)&(ar['responsive'+time]<=1))
                ar['more_dilute'+time]=((ar['amount'+time]>1)&(ar['density'+time]<1)).astype(float)
            ar['hit30']=(ar['first_step']<=360).astype(float)
            ar['hit60']=(ar['first_step']<=720).astype(float)
            np.testing.assert_allclose(ar['minute_capped'],np.minimum(720,ar['first_step'])/12)
            assert (ar['held10']>=ar['held30']).all() and (ar['held30']>=ar['held60']).all()
            flags=['hit30','hit60','held10','held30','held60','more_dilute10','more_dilute60']
            stats=flags+['minute_capped','area10','amount10','density10','responsive10','area60','amount60','density60','responsive60','toward20','away20']
            means={k:int(ar[k].sum()) if k in flags else ar[k].mean() for k in stats}
            summary.append(dict(dose_um=dose,n=n,mode=mode,**means))
            print(dose,mode,*(str(k)+' '+str(round(v,4)) for k,v in means.items() if k in ('hit30','hit60','held60','minute_capped','amount60','area60','density60','more_dilute60','responsive10','responsive60')))
            if mode!='rest':
                np.testing.assert_array_equal(data['rest']['near'],ar['near'])
                for k in stats:
                    v=(ar[k]-data['rest'][k])*(100. if k in flags else 1.)
                    m=v.reshape(-1,8).mean(1)
                    if n==64: lo,hi=limits(m)
                    else:lo,hi=np.sort(draws@m/24)[[499,19499]]
                    effects.append(dict(dose_um=dose,mode=mode,vs='rest',metric=k,units='percentage points' if k in flags else 'native',
                                        estimate=v.mean(),lower=lo,upper=hi))
            data[mode]=ar
        if n==192 and check:
            ref=sorted((r for r in rows(HERE.parent/'analysis/uniform_cells.csv') if r['case']=='selective' and r['radius']=='60'),key=tag)
            assert [tag(r) for r in ref]==ix
            for key in ('held10','held30','held60','hit60','minute_capped'):
                exp=[float(r[key if key!='minute_capped' else 'rmst60']) for r in ref]
                np.testing.assert_allclose(exp,data['rest'][key],atol=1.e-7,rtol=0.)
        regimes[dose]=data
    save(dest,'recycling_summary.csv',summary)
    save(dest,'recycling_effects.csv',effects)
    plot(regimes,dest)
def plot(regimes,dest):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as p
    from matplotlib.lines import Line2D
    p.rcParams.update({'font.size':8.2,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans',
        'text.color':'#142F46','axes.labelcolor':'#142F46','axes.edgecolor':'#8698AA','xtick.color':'#3C5269','ytick.color':'#3C5269',
        'axes.linewidth':.65,'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42})
    fig,aa=p.subplots(2,2,figsize=(6.45,4.62))
    fig.subplots_adjust(left=.104,right=.967,bottom=.12,top=.824,hspace=.72,wspace=.39)
    labels=['Resting','Half resting','Local mix','No exchange']
    cols=['#007865','#507AB6','#403565','#BF4C12']
    marks=['o','s','^','D']
    for ax,h in zip(aa.flat,('A   First contact','B   Uninterrupted lead','C   Nearest tip at 10 min','D   Nearest tip at 60 min')):
        ax.set_title(h,loc='left',fontsize=9.3,fontweight='bold',pad=6)
        ax.grid(axis='y',color='#DFE5EB',lw=.6)
        ax.set_axisbelow(True)
        ax.set_ylim(0,105)
    data=regimes[10000]
    for i,(mode,a) in enumerate(data.items()):
        t=np.arange(721)/12.
        frac=np.mean(a['first_step'][:,None]<=np.arange(721),axis=0)*100.
        aa[0,0].plot(t,frac,color=cols[i],lw=1.45,linestyle=['-','--','-.',':'][i])
        x=np.arange(3)+(i-1.5)*.145
        aa[0,1].bar(x,[100*a['held'+k].mean() for k in ['10','30','60']],width=.131,color=cols[i])
        for j,k in enumerate(('10','60')):
            ax=aa[1,j]
            nums=[a[measure+k] for measure in ('area','amount','density')]
            mean=[v.mean() for v in nums]
            err=[v.reshape(24,8).mean(1).std(ddof=1)/np.sqrt(24) for v in nums]
            ax.errorbar(x,mean,yerr=err,fmt=marks[i],markersize=4,capsize=1.9,elinewidth=1,color=cols[i],zorder=4)
    for ax in aa[0]:
        ax.set_ylabel('Cells (%)')
        ax.set_yticks([0,25,50,75,100])
    aa[0,0].set(xlim=(0,60),xticks=[0,15,30,45,60],xlabel='Time (min)')
    aa[0,1].set(xticks=np.arange(3),xticklabels=['10','30','60'],xlabel='Lead from minute 8 through (min)')
    for ax in aa[1]:
        ax.set(xticks=[0,1,2],xticklabels=['Area','Amount','Density'],xlim=(-.46,2.46),ylim=(0,3.2),yticks=[0,1,2,3],ylabel='Relative to baseline')
        ax.axhline(1,lw=.75,color='#718596',ls='--')
    fig.legend([Line2D([0],[0],color=c,ls=l,marker=m,lw=1.5,markersize=4) for c,l,m in zip(cols,['-','--','-.',':'],marks)],
               labels,loc='upper center',ncol=4,frameon=False,columnspacing=1.55,bbox_to_anchor=(.5,1.005))
    for ext in ('pdf','png'):fig.savefig(dest/('Figure_recycling.'+ext),dpi=400)
    p.close(fig)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--input',type=Path,default=HERE/'runs')
    cli.add_argument('--output',type=Path,default=HERE)
    cli.add_argument('--new-simulation',action='store_true',help='Omit equality with the archived local reference')
    a=cli.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    analyse(a.input,a.output,not a.new_simulation)


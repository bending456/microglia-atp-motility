"""Figures 6 and S10 from paired summaries, with settings held fixed."""
from figures import read,nine,end,K,title,colors,marks,ink,gray,purple,blue,green,orange
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
D=[25,40,50,55,60]
z,c,s,p=[read('priority60_'+k) for k in ['summary','course','speed','paired']]
cold,warm,mid='#155D91','#CD5913','#8A479F'
arms=[('on',cold,'-','o','On'),('switch',mid,':','^','NB'),('off',warm,'--','s','Off')]
def guides(ax):
    ax.grid(axis='y',color='#E0E6EC',linewidth=.46,zorder=0)
    ax.set_axisbelow(True)
def xdist(ax):
    ax.set_xticks(D);ax.set_xlim(23,62);ax.set_xlabel('Starting distance (µm)')
def data(k,mode,d=10000):
    return z[(z.key==k)&(z['mode']==mode)&(z.dose==d)].set_index('radius').loc[D]
def main():
    f,a=nine(title+['Joint contact by time']*3+['Time to first contact']*3,h=6.48,ws=.37,hs=.67,bottom=.074)
    cmap=LinearSegmentedColormap.from_list('bluegray',['#F2F6F9','#ADD7E7','#155478'])
    for j,k in enumerate(K):
        ax=a[j];ax.axvline(30,lw=.85,ls=':',color=gray)
        h=[];rows=[]
        for mode,col,ls,m,label in arms:
            v=c[(c.key==k)&(c['mode']==mode)]
            ax.step(v.minute,v.reached*8,where='post',lw=1.52,color=col,ls=ls,label='No bypass' if label=='NB' else 'Priority '+mode)
            u=data(k,mode)
            h.extend([u.joint30,u.joint60]);rows.extend([label+'  '+str(t) for t in (30,60)])
            a[j+6].plot(D,u.rmst60,color=col,ls=ls,marker=m,mec=col,mfc='white' if mode!='on' else col)
        ax.set(xlim=(0,60),ylim=(-1,67),xticks=[0,15,30,45,60],yticks=[0,16,32,48,64],xlabel='Time (min)')
        if not j:ax.set_ylabel('Cells reached (of 64)')
        if j==1:ax.legend(loc='center left',bbox_to_anchor=(.01,.43),fontsize=6.5,facecolor='white',frameon=True,framealpha=.91,edgecolor='none')
        guides(ax)
        b=a[3+j];h=np.asarray(h)
        b.imshow(h,cmap=cmap,vmin=0,vmax=8,aspect='auto',interpolation='nearest')
        for (row,col),value in np.ndenumerate(h):
            b.text(col,row,str(int(value)),ha='center',va='center',fontsize=7.55,color='white' if value>=6 else ink)
        for i in [1.5,3.5]:b.axhline(i,lw=1.5,color='white')
        b.set_xticks(range(5),D);b.set_yticks(range(6),rows,fontsize=6.8)
        b.tick_params(length=0);b.set_xlabel('Starting distance (µm)')
        for spine in b.spines.values():spine.set_visible(False)
        ax=a[6+j];xdist(ax);guides(ax)
        ax.set_ylim(0,62);ax.set_yticks([0,15,30,45,60])
        if not j:ax.set_ylabel('Restricted mean (min)')
    end(f,6)

def supp():
    f,a=nine(['Uniform slowing','Pausing','Selective slowing','Rising series','Falling series','Turnover sensitivity','Speed contrast','Advance contrast','Timing by control'],h=6.58,ws=.40,hs=.75,bottom=.072)
    for j,k in enumerate(K):
        ax=a[j]
        for d,col,m in zip([100,1000,3000,10000],[gray,green,blue,orange],['D','^','o','s']):
            x=data(k,'on',d);y=data(k,'off',d)
            ax.plot(D,y.rmst60-x.rmst60,marker=m,color=col,label=f'{d/1000:g} mM',ms=3.4)
        ax.set(ylim=(-3,45),yticks=[0,10,20,30,40]);xdist(ax);guides(ax)
        if j==0:ax.set_ylabel('Off − on (min)')
        if j==1:ax.legend(loc='upper left',fontsize=6.4)
    for ax,study,keys,cols,mks in [(a[3],2019,['rise11'],[blue],['o']),(a[4],2024,K+['sensing22'],colors+[purple],marks+['D'])]:
        for k,col,m in zip(keys,cols,mks):
            for mode,ls in [('on','-'),('off','--')]:
                v=s[(s.key==k)&(s['mode']==mode)&(s.study==study)&(s.rule=='arrival')].set_index('radius').loc[D]
                ax.plot(D,v.mae,marker=m,mfc=col if mode=='on' else 'white',ms=3.2,color=col,ls=ls,label='Priority '+mode)
        guides(ax);xdist(ax);ax.set_ylim(bottom=0)
    a[3].legend(loc='upper left',fontsize=6.5)
    a[3].set_ylabel('Speed MAE (µm/min)')
    for k,col,m,label in zip(K,colors,marks,['Uniform','Pausing','Selective']):
        v=s[(s.key==k)&(s.radius==40)&(s.rule=='arrival')&(s.study==2024)].set_index('mode').loc[['enzyme1','enzyme10','on']]
        a[5].plot([0,1,2],v.mae,marker=m,ms=3.7,label=label,color=col)
    guides(a[5]);a[5].set_xticks([0,1,2],['1×','10×','100×'])
    a[5].set(xlim=(-.15,2.15),xlabel='Bath-rate multiplier',ylabel='MAE (µm/min)',ylim=(0,.19))
    a[5].legend(fontsize=6.35,loc='upper right')
    controls=['on','switch','off','reach','enzyme1','enzyme10','gate','bdf']
    labels=['On','NB','Off','75 µm','1×','10×','Gate','BDF']
    both=p[(p.key1=='spare11')&(p.key2=='slow10')]
    for ax,metric,units in [(a[6],'early','µm/min'),(a[7],'advance','µm')]:
        part=both[both.metric==metric].set_index('mode').reindex(controls)
        ax.axhline(0,lw=.7,c=gray)
        ax.vlines(range(8),part.lo,part.hi,color=gray,lw=1.15)
        ax.scatter(range(8),part['mean'],c=[cold,mid,warm]+[green]*5,s=14,zorder=3,edgecolor='white',lw=.35)
        ax.set_ylabel('Selective − uniform ('+units+')');guides(ax)
        if metric=='early':ax.set_ylim(-.245,.012)
    for k,col,m in zip(K,colors,marks):
        v=z[(z.key==k)&(z.radius==60)&(z.dose==10000)].set_index('mode').reindex(controls)
        a[8].scatter(range(8),v.rmst60,color=col,marker=m,s=16,alpha=.88,edgecolor='white',lw=.3)
    a[8].set(ylim=(0,62),yticks=[0,15,30,45,60],ylabel='Restricted mean (min)');guides(a[8])
    for ax in a[6:]:
        ax.set_xticks(range(8),labels,rotation=51,ha='right',fontsize=6.8)
        ax.set_xlim(-.5,7.45)
    end(f,'S10')
if __name__=='__main__':
    main()
    supp()

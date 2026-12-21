"""Generate compact diagnostic tables from the two movies and frozen simulations.
No model fitting or animal-level inference. See README.md for assumptions."""
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
def csv(name):
    return pd.read_csv(here / name)
def save(df,name):
    df.to_csv(here / name,index=False,float_format='%.7g')

# A shape index analogous to Kozai et al. Eq. 1. Membership fixed at t=0.
raw=csv('primary_lengths.csv')
assert len(raw)==11*64*6
mx=raw.groupby(['stage','prep','cell','initial_orientation'],sort=False)[['initial_um','final_um']].max().unstack()
far=mx.xs('away',axis=1,level=1)
near=mx.xs('toward',axis=1,level=1)
ratio=2*far/(far+near)
assert len(ratio)==704 and ratio.notna().all().all()
ratio.columns=['initial_index','index_20min']
save(ratio.reset_index(),'shape_cells.csv')
mean=ratio.groupby('stage',sort=False).mean().reset_index()
mean['n_simulated']=64
save(mean,'shape_means.csv')

# Continuous display intensity for both movies and pixel occupancy as additional proxy.
p=csv('movie_sector_timeseries.csv')
p=p.query('inner_um==10 and outer_um==24 and half_angle==45')
p_rows=[]
for (mode,soma,side),z in p.groupby(['mode','soma','sector']):
    z=z.sort_values('relative_min').set_index('relative_min')
    pre=z.loc[-30:-2,'mean'].rolling(5).mean().dropna()
    assert len(pre)==25
    base=z.loc[-6:-2,'mean'].mean()
    for t in [5,10,15,20,25,30,35,40,45]:
        post=z.loc[t-4:t,'mean'].mean()
        p_rows.append(dict(mode=mode,soma=soma,sector=side,end_min=t,base=base,pre_low=pre.min(),pre_high=pre.max(),
            after=post,change_pct=100*(post/base-1),below=int(post<pre.min()),above=int(post>pre.max())))
pr=pd.DataFrame(p_rows)
save(pr,'pietramale_comparison.csv')
s=csv('sun_sensitivity.csv')
q=s.query("inner==15 and outer==32 and sector_width==90 and minute==20")
rows=[]
for r in q[q.threshold=='mean'].itertuples():
    counts=q[(q.tracking==r.tracking)&(q.soma==r.soma)&(q.threshold=='60')].iloc[0]
    for side in ['front','back','lateral']:
        delta=getattr(r,side+'_change')
        value=getattr(r,side)
        rows.append(dict(soma=r.soma,mode=r.tracking,side=side,baseline=value-delta,value=value,
                         raw_change=delta,change_pct=100*delta/(value-delta),occupancy_change_pp=counts[side+'_change']))
save(pd.DataFrame(rows),'sun_comparison.csv')
# Alternative locations, metrics, and baselines are sensitivities, not replicates.
y=s.query('minute==20')
sun_q=y.groupby(['tracking','soma']).agg(specifications=('both','size'),concordant=('both','sum')).reset_index()
save(sun_q,'sun_robustness.csv')
p0=csv('movie_sector_changes.csv').query("window_start==16")
ab=p0.pivot(index=['soma','mode','inner_um','outer_um','half_angle','baseline_start'],columns='sector',
            values=['mean_pct','mean_over_soma_pct','above64_pct','above96_pct','above128_pct','above160_pct'])
x=ab.xs('toward',axis=1,level=1)
y=ab.xs('away',axis=1,level=1)
assert np.isfinite(x.values).all() and np.isfinite(y.values).all()
agree=((x>0)&(y<0)).sum(axis=1)
out=agree.groupby(['soma','mode']).agg(['sum','size']).reset_index()
out.columns=['soma','mode','concordant','options']
out['specifications']=out['options']*len(x.columns)
save(out.drop(columns=['options']),'pietramale_robustness.csv')
print(mean.round(3).to_string(index=False))
print(pr.query("mode=='fixed' and end_min==20").round(2).to_string(index=False))
print(sun_q.to_string(index=False))
print(out.to_string(index=False))


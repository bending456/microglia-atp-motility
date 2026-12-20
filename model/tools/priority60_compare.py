"""Secondary paired analyses and manuscript source tables. Run after priority60_score.py."""
from pathlib import Path
import numpy as np
import pandas as pd
import shutil
from priority60_score import BASE, KEY
dest=BASE.parents[2]/'manuscript/bioRxiv_60min/source_data'
profiles=['slow10','pause11','spare11']

def compare():
    d=pd.read_csv(BASE/'preparations.csv')
    summary=pd.read_csv(BASE/'summary.csv')
    a=d[(d.dose==10000)&(d.radius==60)]
    by={(k,m):z.sort_values('group').set_index('group') for (k,m),z in a.groupby(['key','mode'])}
    rows=[]
    for m in ['on','switch','off','enzyme1','enzyme10','gate','bdf','reach']:
        pairs=[('spare11','slow10'),('pause11','slow10')]
        if m=='on':pairs.extend([('spare11','slow11'),('spare10','slow10')])
        for k,h in pairs:
            if (k,m) not in by or (h,m) not in by:continue
            for field in ['early','advance','all_advance','rmst30','rmst60','late60','hit60','joint60']:
                v=by[k,m][field]-by[h,m][field]
                rows.append(dict(mode=m,key1=k,key2=h,metric=field,n=len(v),mean=v.mean(),std=v.std(),
                                 lo=v.min(),hi=v.max(),n_positive=(v>0).sum(),n_negative=(v<0).sum(),
                                 earliest=min(by[k,m]['first'].min(),by[h,m]['first'].min())))
    delta=pd.DataFrame(rows)
    delta.to_csv(BASE/'paired.csv',index=False,float_format='%.12g')
    print(delta[(delta.key1=='spare11')&(delta.key2=='slow10')&delta.metric.isin(['early','advance'])].round(4).to_string(index=False))
    rows=[]
    for k in profiles:
        if (k,'bdf') not in by:continue
        with np.load(BASE/'tracks'/f'{k}_bdf_10000.npz') as ref,np.load(BASE/'tracks'/f'{k}_on_10000.npz') as fast:
            x=fast['tips'][4::5]; y=ref['tips']
            assert np.array_equal(x[:,0],y[:,0])
            gap=np.linalg.norm(x-y,axis=-1)
            gt=np.abs(fast['gate'][4::5]-ref['gate'])
            for j,group in enumerate(ref['groups']):
                q=dict(key=k,group=group,avg_gap=gap[j].mean(),end_gap=gap[j,-1].mean(),max_gap=gap[j].max(),
                       avg_gate_error=gt[j].mean(),max_gate_error=gt[j].max())
                for field in ['early','advance','hit30','hit60','joint30','joint60','rmst60','v2024_arrival']:
                    q[field+'_bdf_minus_fast']=by[k,'bdf'].loc[group,field]-by[k,'on'].loc[group,field]
                rows.append(q)
    if rows:
        b=pd.DataFrame(rows)
        b.to_csv(BASE/'solver.csv',index=False,float_format='%.12g')
        print(b.groupby('key').mean(numeric_only=True).round(5).T)
    if dest.is_dir():
        for f in ['summary','preparations','cells','course','contrasts','speed','paired','solver']:
            if (BASE/(f+'.csv')).is_file():shutil.copyfile(BASE/(f+'.csv'),dest/('priority60_'+f+'.csv'))
    print('preparations with departures',d[d.lost>0].groupby(['key','mode']).lost.sum())
    print('largest individual cap residual',d.cap_excess.max())
    print('No-source contact counts by radius')
    print(summary.query('dose==0 & mode=="on"')[['radius','hit60','joint60','lost']])

if __name__=='__main__': compare()

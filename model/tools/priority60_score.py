"""Read raw trajectories, no simulator imports. Report preparation, cell and time summaries."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1]/'results/priority60'
OUT=BASE/'scored'
KEY=['key','mode','dose','radius']
TARGET={2019:{1000:1.5,3000:2.7,10000:5.3},2024:{1000:1.54,3000:1.22,10000:.97}}

def speed(x,study,stop):
    stride,last=(6,240) if study==2019 else (4,360)
    x=x[:last+1:stride]
    r=np.linalg.norm(x,axis=-1)
    hit=r<=2
    end=np.where(hit.any(axis=0)&stop,hit.argmax(axis=0),len(r)-1)
    keep=(r[0]>2)&(r[0]>r[(end,*np.indices(end.shape))])
    d=np.linalg.norm(np.diff(x,axis=0),axis=-1)
    v=(d*(np.arange(len(d))[:,None,None]<end)).sum(0)*(12/stride)/np.maximum(end,1)
    if study==2019:
        return (v[keep].mean() if keep.sum()>=3 else np.nan),keep.sum()
    ok=keep.sum(1)>=3
    return (np.mean([v[i,keep[i]].mean() for i in np.flatnonzero(ok)]) if ok.any() else np.nan),ok.sum()

def score(path,force):
    dest=OUT/(path.stem+'.csv')
    if not force and dest.exists() and dest.stat().st_mtime>path.stat().st_mtime:return
    with np.load(path) as z:
        rows=json.loads(str(z['verification']))
        xy,rank,gate,adp,flags=(z[k] for k in ['tips','ranks','gate','adp','enabled'])
    cells=[];series=[]
    for idx,row in enumerate(rows):
        lab={k:row[k] for k in KEY+['group']}
        x=xy[idx]
        r=np.linalg.norm(x,axis=-1)
        nearest=r.min(-1)
        hit=nearest<=2
        cum=np.logical_or.accumulate(hit,axis=0)
        joint=hit.all(axis=1)
        t=np.where(hit.any(0),hit.argmax(0)/12,np.inf)
        l=rank[idx]
        valid=(l>=0)&(~cum[:-1])
        same=(l==r[:-1].argmin(-1))[valid]
        on=np.take_along_axis(flags[idx],l[...,None],axis=-1)[...,0][valid]
        row.update(early=np.linalg.norm(np.diff(x[:121:4],axis=0),axis=-1).sum(0).mean()/10,
                   advance=(nearest[0]-nearest[120]).mean(),all_advance=(r[0]-r[120]).mean(),
                   closest=same.mean() if same.size else np.nan,leader_on=on.mean() if on.size else np.nan,
                   first_joint=joint.argmax()/12 if joint.any() else np.nan,first=t.min() if np.isfinite(t.min()) else np.nan,
                   lost=(cum & ~hit).any(axis=0).sum(),lost_after30=(cum[361:]&~hit[361:]).any(0).sum(),
                   new_losses=((hit[360:-1])&~hit[361:]).any(0).sum(),gate10=gate[idx,:120].mean(),
                   mean_gate=gate[idx].mean(),mean_adp10=adp[idx,:120].mean(),end=hit[-1].sum())
        for mn in [30,45,60]:
            k=mn*12+1
            row.update({f'hit{mn}':cum[k-1].sum(),f'joint{mn}':int(joint[:k].any()),f'rmst{mn}':np.minimum(t,mn).mean(),
                        f'late{mn}':hit[k-120:k].sum(1).mean(),f'late_joint{mn}':joint[k-120:k].mean()})
        for i,v in enumerate(t):
            cells.append(dict(lab,cell=i+1,minutes=min(60,v),event=int(np.isfinite(v)),ever_left=int((cum[:,i]&~hit[:,i]).any()),
                          end_distance=nearest[-1,i],start_distance=nearest[0,i]))
        if row['radius']==60 and row['dose']==10000:
            for i in range(0,721,6):
                series.append(dict(lab,minute=i/12,here=hit[i].sum(),reached=cum[i].sum(),simultaneous=int(joint[i]),joint_so_far=int(joint[:i+1].any())))
        for study in TARGET:
            for rule in ['arrival','movie']:
                s,n=speed(x,study,rule=='arrival')
                row[f'v{study}_{rule}']=s
                row[f'n{study}_{rule}']=n
    for suffix,arr in [('_series',series),('_cells',cells),('',rows)]:
        if arr:pd.DataFrame(arr).to_csv(OUT/(path.stem+suffix+'.csv'),index=False,float_format='%.12g')

def combine(paths):
    def read(suffix):
        files=[OUT/(p.stem+suffix+'.csv') for p in paths]
        return pd.concat([pd.read_csv(f) for f in files if f.is_file()],ignore_index=True)
    def save(df,name):
        df.to_csv(BASE/(name+'.csv'),index=False,float_format='%.12g')
    df=read('').sort_values(KEY+['group'])
    assert not df.duplicated(KEY+['group']).any()
    cells=read('_cells').sort_values(KEY+['group','cell'])
    assert len(cells)==8*len(df)
    save(df,'preparations');save(cells,'cells')
    save(read('_series').groupby(KEY+['minute'],as_index=False).mean(numeric_only=True).drop(columns='group'),'course')
    agg={k:('sum' if k.startswith(('hit','joint','lost','new_losses')) or k=='end' else 'mean') for k in df.select_dtypes('number').columns if k not in KEY+['group']}
    summary=df.groupby(KEY,as_index=False).agg(agg)
    save(summary,'summary')
    a=[]
    for (key,mode,radius),z in summary.groupby(['key','mode','radius']):
        for study,targets in TARGET.items():
            doses=z.set_index('dose').reindex(list(targets))
            for rule in ['arrival','movie']:
                field=f'v{study}_{rule}'
                pred=doses[field].values
                if np.isnan(pred).any():continue
                q=df[(df.key==key)&(df['mode']==mode)&(df.radius==radius)&(df.dose.isin(targets))]
                a.append(dict(key=key,mode=mode,radius=radius,study=study,rule=rule,valid_preps=q[field].count(),
                   v1=pred[0],v3=pred[1],v10=pred[2],mae=np.abs(pred-list(targets.values())).mean()))
    save(pd.DataFrame(a),'speed')
    contrasts=[]
    for (key,dose,radius),g in df.groupby(['key','dose','radius']):
        by={k:m.set_index('group').sort_index() for k,m in g.groupby('mode')}
        if 'on' not in by:continue
        for mode in by:
            if mode=='on':continue
            for field in ['rmst30','rmst60','hit30','hit60','joint30','joint60','late60','advance','early','gate10']:
                diff=by[mode][field]-by['on'][field]
                assert len(diff)==8 and not diff.isna().any()
                contrasts.append(dict(key=key,dose=dose,radius=radius,contrast=mode+' minus on',metric=field,
                 mean=diff.mean(),sd=diff.std(),minimum=diff.min(),maximum=diff.max(),n_positive=(diff>1e-8).sum(),
                 n_negative=(diff< -1e-8).sum()))
    save(pd.DataFrame(contrasts),'contrasts')
    print(len(paths),'files',len(df),'runs',df.old_max_abs.count(),'prefixes',df.old_max_abs.max(),'max error')
    print('geometry',df.geometry_violations.sum(),'vmax',df.vmax.max(),'pause and bounds passed; smallest ADP',df[df.dose>0].min_adp.min())
    print(summary.query('dose==10000 & radius==60')[['key','mode','hit30','hit60','joint30','joint60','rmst60','late60','lost','leader_on']].round(3).to_string(index=False))
    return df

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--force',action='store_true')
    a.add_argument('--partial',action='store_true')
    arg=a.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    paths=sorted(p for p in (BASE/'tracks').glob('*.npz') if 'partial' not in p.name)
    for path in paths:score(path,arg.force)
    d=combine(paths)
    if not arg.partial:
        assert len(paths)==75 and len(d)==2112 and d.old_max_abs.count()==496
        assert not d.geometry_violations.sum()
        assert (d.loc[d.dose>0,'min_adp']>0).all()
        for names in [('spare11_off_10000','slow11_off_10000'),('pause11_on_0','pause11_off_0')]:
            with np.load(BASE/'tracks'/(names[0]+'.npz')) as x,np.load(BASE/'tracks'/(names[1]+'.npz')) as y:
                ix=slice(None) if names[1].endswith('_0') else slice(4,None,5)
                np.testing.assert_allclose(x['tips'][ix],y['tips'],atol=1e-9,rtol=0)



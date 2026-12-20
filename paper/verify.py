"""Check the paper and deposited tables without running the model.

Use `python verify.py --complete` to require all 75 one-hour jobs, including
the three BDF reference sets. A draft may omit only pending reference sets.
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from sections import texts,labels,equations,n_main,n_supp
BASE=Path(__file__).resolve().parent
def data(name,folder="source_data"):
    return pd.read_csv(BASE/folder/(name+".csv"))
def csv_files(folder):
    return sorted(p for p in (BASE/folder).rglob('*') if p.is_file() and p.name.lower().endswith(('.csv','.csv.gz')))
source_files=csv_files('source_data')
parameter_files=csv_files('parameters')
for files,minimum in ((source_files,35),(parameter_files,10)):
    assert len(files)>=minimum
    for path in files:
        peek=pd.read_csv(path,nrows=1)
        assert not peek.empty,path
assert len(data('candidates','parameters'))==75
assert n_main>=5 and n_supp>=9 and equations>=40
for i in range(1,equations+1):
    for ext in ('pdf','png'):
        path=BASE/f'equations/eq_{i:02d}.{ext}'
        assert path.stat().st_size>1000,path
print(f'{n_main} main and {n_supp} supplementary figures, {equations} equations, '
      f'{len(source_files)} source files and {len(parameter_files)} parameter tables.')
for key in labels:
    for ext in ['pdf','png']:
        assert (BASE/f'figures/figure_{key}.{ext}').stat().st_size>1000
q=data('receptor_generators','parameters')
assert len(q)==324 and q.scheme.nunique()==7
for name,table in q.groupby('scheme'):
    a,b=[table.pivot(index="i",columns="j",values=field).to_numpy() for field in ('Q0_per_s','Q1_per_uM_s')]
    for matrix in (a,b):
        assert np.isfinite(matrix).all()
        assert np.all(matrix[~np.eye(len(matrix),dtype=bool)]>=0)
        np.testing.assert_allclose(matrix.sum(1),0,atol=1e-10)
    if name.startswith('P2Y'):
        expected=1000 if name=='P2Y_Gq' else 300*int(name.split('_')[-1][:-1]) if 'desens' in name else 300
        for level in (0.01,1,10,1000):
            matrix=a+level*b
            i=np.arange(4)
            j=(i+1)%4
            np.testing.assert_allclose(np.prod(matrix[i,j])/np.prod(matrix[j,i]),expected,rtol=1e-12)
r=data('signal_receptors')
assert r.max_sum_error.max()<1.3e-10
assert r.min_p.min()>-1e-12 and r.max_p.max()<1+1e-12
s=data('signal_traces')
m=s.pivot(index=['desens_fold','t_s'],columns='solver',values='gate').dropna()
assert len(m)==4*37 and (m.Fast-m.BDF).abs().max()<.012
p=data('prepared')
d=data('nearest')
assert len(d)==3*8*361
for key,arrived,joint in [('slow10',39,0),('pause11',60,4),('spare11',60,5)]:
    z=p[(p.key==key)&(p.radius==60)&(p.dose_uM==10000)].sort_values("group")
    assert len(z)==8 and z.early_contact.sum()==0
    samples=d[d.key==key].sort_values(['group','seconds'])
    assert np.array_equal(samples.seconds,np.tile(np.arange(0,1801,5),8))
    distances=samples.filter(regex="^cell_").to_numpy().reshape(8,361,8)
    hit=distances<=2.
    np.testing.assert_array_equal(hit.any(1).sum(1),z.reached)
    np.testing.assert_array_equal(hit.all(2).any(1),z.simultaneous)
    np.testing.assert_allclose(hit[:,-120:].sum(2).mean(1),z.late_cells)
    np.testing.assert_allclose((distances[:,0]-distances[:,120]).mean(1),z.nearest_advance,atol=1e-5)
    assert z.reached.sum()==arrived and z.simultaneous.sum()==joint
w=data("wall")
for key,rev in [('slow10',25),('settle',22),('spare11',25)]:
    z=w[w.motor==key]
    assert len(z)==80 and z.intact_um.mean()>0>z.block_um.mean()
    assert [int(((z.intact_um>d)&(z.block_um< -d)).sum()) for d in [0,20,40]]==[rev,16,8]
states=data('tissue_states')
assert (states.state_block==states.state_intact).sum()==72
pairs=data('local_pairs')
n=['key','observer','arm','metric','dose']
est=pairs.groupby(n).change.agg(['mean','sem','size'])
mixed=data('local_mixed').set_index(n).loc[est.index]
assert (est['size']==4).all()
np.testing.assert_allclose(est['mean'],mixed.change,atol=1e-10)
np.testing.assert_allclose(est['sem'],mixed.se,atol=1e-10)
f=data('robust_selection').set_index(['study','family'])
assert f.loc[2024,'slow'].selection*256==221 and f.loc[2024,'sensing'].movie_selection*256==242
# An independent finite-population check of Equation A36, enumerating all k=3 subsets.
v=np.array([.3,.85,1.25,1.45,2.15,2.90])
u=np.array([np.mean(x) for x in combinations(v,3)])
np.testing.assert_allclose([u.mean(),u.var()],[v.mean(),(1-3/len(v))*v.var(ddof=1)/3])
print('Verified manuscript counts, receptor matrices, pulse check, 24 contact histories, tissue pairs, local perturbations and selection frequencies.')

def verify_hour(complete=False):
    """Recompute the one-hour endpoints from the deposited cell records.

    Only full eight-preparation BDF batches may be pending in a draft. The
    --complete flag makes all three reference batches mandatory.
    """
    def read(k):
        return data('priority60_'+k)
    def same(a,b):
        np.testing.assert_allclose(a,b,atol=2e-9,rtol=2e-9,equal_nan=True)
    keys=['key','mode','dose','radius']
    unit=keys+['group']
    z=read('preparations').set_index(unit).sort_index()
    cells=read('cells').set_index(unit+['cell']).sort_index()
    summary=read('summary').set_index(keys).sort_index()
    assert z.index.is_unique and cells.index.is_unique and summary.index.is_unique
    design=set()
    down=('pause11','spare11','slow10')
    for name in down+('rise11','sensing22'):
        for mode in ('on','off'):
            for dose in (100,1000,3000,10000):
                for radius in (25,40,50,55,60):
                    design.add((name,mode,dose,radius))
    for name in down:
        for radius in (25,40,50,55,60):
            design.add((name,'switch',10000,radius))
        design.add((name,'reach',10000,60))
        for mode in ('enzyme1','enzyme10','gate'):
            for radius in (40,60):
                design.add((name,mode,10000,radius))
            if mode!='gate':
                for dose in (1000,3000):
                    design.add((name,mode,dose,40))
    for mode in ('on','off'):
        for radius in (25,40,50,55,60):
            design.add(('pause11',mode,0,radius))
    design.update({('slow11','on',10000,60),('spare10','on',10000,60),('slow11','off',10000,60)})
    refs={(name,'bdf',10000,60) for name in down}
    observed=set(summary.index)
    missing=refs-observed
    assert observed==design|(refs-missing), (design-observed,observed-design-refs)
    assert not (complete and missing),missing
    jobs={k[:3] for k in observed}
    assert len(jobs)==75-len(missing) and len(z)==2112-8*len(missing)
    assert set(z.index)=={(*k,g) for k in observed for g in range(245,253)}
    assert set(cells.index)=={(*k,c) for k in z.index for c in range(1,9)}
    archived=np.array([m=='on' and d>0 and r in (25,40,60) for k,m,d,r,g in z.index])
    assert archived.sum()==496 and np.array_equal(z.old_max_abs.notna(),archived)
    assert z.old_max_abs[archived].between(0.,1.e-8).all()
    assert (z.geometry_violations==0).all() and (z.cap_excess<=1.e-7).all()
    zero=z.index.get_level_values('dose')==0
    assert (z.min_adp[zero]==0.).all() and (z.min_adp[~zero]>0.).all()
    assert cells.event.isin([0,1]).all() and cells.minutes.between(0,60).all()
    assert (cells.minutes[cells.event==0]==60).all()
    for t in (30,45,60):
        events=(cells.event.eq(1)&cells.minutes.le(t)).groupby(level=unit).sum()
        censored=cells.minutes.clip(upper=t).groupby(level=unit).mean()
        joint=z.first_joint.le(t).astype(int)
        same(events,z[f'hit{t}'])
        same(censored,z[f'rmst{t}'])
        same(joint,z[f'joint{t}'])
        assert events[joint==1].eq(8).all()
        same(events.groupby(level=keys).sum(),summary[f'hit{t}'])
        same(censored.groupby(level=keys).mean(),summary[f'rmst{t}'])
        same(joint.groupby(level=keys).sum(),summary[f'joint{t}'])
    same(cells.ever_left.groupby(level=unit).sum(),z.lost)
    course=read('course').set_index(keys+['minute']).sort_index()
    assert course.index.is_unique
    assert set(course.index)=={(*k,t/2) for k in observed if k[2:]==(10000,60) for t in range(121)}
    for t in (30,45,60):
        slice_t=course.xs(t,level='minute')
        same(8*slice_t.reached,summary.loc[slice_t.index,f'hit{t}'])
        same(8*slice_t.joint_so_far,summary.loc[slice_t.index,f'joint{t}'])
    old=data('prepared').rename(columns={'dose_uM':'dose'}).assign(mode='on').set_index(unit)
    common=z.index.intersection(old.index)
    assert len(common)>=24
    for before,now in [('simultaneous','joint30'),('reached','hit30'),('late_cells','late30')]:
        same(old.loc[common,before],z.loc[common,now])
    targets={2019:[1.50,2.70,5.30],2024:[1.54,1.22,.97]}
    for r in read('speed').itertuples():
        observed_speeds=[r.v1,r.v3,r.v10]
        field=f'v{r.study}_{r.rule}'
        trials=[z.loc[(r.key,r.mode,d,r.radius),field] for d in (1000,3000,10000)]
        assert sum(trial.count() for trial in trials)==r.valid_preps
        same([trial.mean() for trial in trials],observed_speeds)
        same(np.abs(np.subtract(observed_speeds,targets[r.study])).mean(),r.mae)
    for r in read('paired').itertuples():
        a,b=(z.loc[(k,r.mode,10000,60),r.metric] for k in (r.key1,r.key2))
        delta=a-b
        assert len(delta)==r.n==8 and not delta.isna().any()
        same([delta.mean(),delta.std(),delta.min(),delta.max()],[r.mean,r.std,r.lo,r.hi])
    if refs-missing:
        solver=read('solver')
        assert len(solver)==8*(len(refs)-len(missing))
        for row in solver.to_dict('records'):
            k,g=row['key'],row['group']
            fast=z.loc[(k,'on',10000,60,g)]
            slow=z.loc[(k,'bdf',10000,60,g)]
            for col,value in row.items():
                if col.endswith('_bdf_minus_fast'):
                    metric=col.removesuffix('_bdf_minus_fast')
                    same(slow[metric]-fast[metric],value)
    grouped={k:v.droplevel(keys) for k,v in z.groupby(level=keys)}
    contrasts=read('contrasts')
    assert len(contrasts)==10*sum(m!='on' and (k,'on',d,r) in grouped for k,m,d,r in grouped)
    for row in contrasts.itertuples():
        key,mode,dose,radius=row.key,row.contrast.removesuffix(' minus on'),row.dose,row.radius
        a,b=(grouped[key,m,dose,radius][row.metric] for m in [mode,'on'])
        delta=a.to_numpy()-b.to_numpy()
        same([delta.mean(),delta.std(ddof=1),delta.min(),delta.max()],
             [row.mean,row.sd,row.minimum,row.maximum])
    if (BASE/'source_data/tracking_scores.csv').exists():
        track=['study','key','endpoint','sigma_um']
        track_scores=data('tracking_scores').set_index(track).sort_index()
        track_by_dose=data('tracking_by_dose').set_index(track+['dose_uM']).sort_index()
        assert len(track_scores)==96 and len(track_by_dose)==288
        assert track_scores.index.is_unique and track_by_dose.index.is_unique
        for i,dose in enumerate([1000,3000,10000]):
            obs=track_by_dose.xs(dose,level='dose_uM')
            same(obs.path,track_scores[['v1','v3','v10'][i]])
            same(obs.article_um_min,[targets[study][i] for study in obs.index.get_level_values(0)])
        same((track_by_dose.path-track_by_dose.article_um_min).abs().groupby(level=track).mean(),track_scores.mae_um_min)
        for (year,name,rule,sigma),s in track_scores.iterrows():
            if sigma==0 and (name,'on',1000,40) in grouped:
                same([grouped[name,'on',d,40][f'v{year}_{rule}'].mean() for d in (1000,3000,10000)],
                     [s.v1,s.v3,s.v10])
    if (BASE/'source_data/wall60_pairs.csv').exists():
        pairs=data('wall60_pairs')
        layouts=data('wall60_layouts')
        assert len(pairs)==240 and len(layouts)==18
        assert not pairs.duplicated(['motor','group','cell']).any()
        for row in layouts.itertuples():
            v=pairs[pairs.motor==row.motor]
            if row.layout!='pooled':
                v=v[v.group==int(row.layout)]
            assert len(v)==row.source_pairs and v.any_excess.sum()==row.source_affected_pairs
            if row.subset=='omit_any_excess':
                v=v[v.any_excess==0]
            assert len(v)==row.n_pairs and len(v)+row.excluded_pairs==row.source_pairs
            same([round(v.intact_um.mean(),8),round(v.block_um.mean(),8)],[row.intact_mean_um,row.blocked_mean_um])
            for cut in (0,5,20):
                assert ((v.intact_um>cut)&(v.block_um< -cut)).sum()==getattr(row,f'reversed_gt{cut}_um')
    print(f'Checked {len(jobs)}/75 job combinations, {len(z)}/2112 preparations, '
          f'{len(cells)} cell records, 496 first-half checks and the paired outcomes.')
    if missing:
        print('Draft only. Reference batches outstanding:', sorted(missing))

import sys
if (BASE/'source_data/priority60_preparations.csv').exists() or n_main>=6 or '--complete' in sys.argv:
    verify_hour(complete='--complete' in sys.argv)
if n_main==8:
    from check_controls import check
    check()


if n_supp>=16:
    assert equations==53 and len(source_files)==98
    o=data('review_observers')
    assert len(o)==480 and not o.duplicated(['key','dose','group','sigma_um']).any()
    v=o.query('sigma_um==0').merge(data('refit_preparations').query('radius==40'),
                                    on=['key','dose','group'],validate='one_to_one')
    assert len(v)==120
    for key in ('arrival','movie'):
        np.testing.assert_allclose(v[key],v['v2024_'+key],atol=1e-10,rtol=0)
    np.testing.assert_allclose(v.nearest_speed/v.other_speed,v.ratio,atol=1e-8)
    assert (data('review_paired_refits').delay_off_minus_on>0).all()
    assert (data('review_dose_pairs').excess_delay_10_vs_1>0).all()
    assert data('review_geometry').truncated.tolist()==[283,143,45,17,6]
    assert data('review_geometry').contact_at_zero.tolist()==[1,0,0,0,0]
    z=data('review_random_by_rank')
    assert z.groupby('motor').cells.sum().eq(64).all()
    assert z.query('rank==2').arrived.tolist()==[11,12,12]
    assert data('review_matched').max_path_difference.max()<2e-13
    assert len(data('review_threshold'))==480
    print('Verified the additional stored-trajectory analyses and Appendix A13.')

    # S14 and S15: use unrounded preparation means throughout.
    paired=data('budget_sensitivity').query("mode=='off'").set_index('key')
    controls=paired.loc[['pause11','spare11','slow10'],'control_eff']
    assert ', '.join(f'{x:.3f}' for x in controls)=='0.135, 0.135, 0.134'
    assert any('corresponding off values were 0.135, 0.135 and 0.134' in t for t in texts)
    e=o.query('sigma_um==0.10')
    assert len(e)==120 and e.radius.eq(40).all()
    idx=['mode','family','dose']
    assert e.groupby(idx).group.nunique().eq(8).all()
    means=e.groupby(idx)[['arrival','movie']].mean()
    targets=means.index.get_level_values('dose').map({1000:1.54,3000:1.22,10000:0.97})
    err=means.sub(targets,axis=0).abs().groupby(level=[0,1]).mean()
    gaps=np.array([err.loc[('off',off)]-err.loc[('on',on)] for on,off in
                   [('pause','pause'),('spare','slow'),('slow','slow')]])
    np.testing.assert_array_equal(np.round(gaps,3),[[-.019,.036],[-.009,.003],[-.018,-.005]])
    assert (np.abs(gaps)<.020).sum()==5
    np.testing.assert_array_equal(np.round([err.arrival.min(),err.arrival.max()],3),[.202,.263])
    assert any('0.202–0.263' in t and 'five of the six' in t for t in texts)
    assert any('0.019, 0.009 and 0.018' in t and '+0.036, +0.003 and −0.005' in t for t in texts)
    print('Verified the reported S14 efficiencies and the six S15 contrasts.')

"""Post hoc checks for the 50-page leader-controls draft. No simulations or refitting.
Run in the figure directory after regenerating the one-hour trajectories. See REPRODUCE.md.
Time points are recorded every 5 seconds. Doses in source data are in micromolar.
"""
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
from argparse import ArgumentParser
parser=ArgumentParser(description=__doc__)
parser.add_argument('--model',type=Path,default=here.parents[1]/'model')
parser.add_argument('--output-dir',type=Path,default=here/'source_data')
args=parser.parse_args()
tables=here/'source_data'
raw=args.model.resolve()/'results'
out=args.output_dir.resolve()
out.mkdir(parents=True,exist_ok=True)
def read(name):
    return pd.read_csv(tables / (name + '.csv'))
def save(name, records):
    pd.DataFrame(records).to_csv(out / ('review_' + name + '.csv'), index=False, float_format='%.11g')

motors = {'pause11':'pausing', 'spare11':'selective', 'slow10':'uniform'}
arms = [('pausing','pause','pause'), ('selective','spare','slow'), ('uniform','slow','slow')]
test = read('refit_preparations')
fresh = read('refit_fresh_preparations')
assert len(test) == 360 and len(fresh) == 40
targets = np.array([1.54, 1.22, .97])
markers = read('audit_figure3_points').query("panel=='E' and region=='CA1' and genotype=='APOE3'")
summary = markers.groupby('dose_mM').value.agg(['mean','sem','count']).loc[[1,3,10]]
save('marker_targets', summary.reset_index())
screen = read('refit_screen')
pred = ['v1','v3','v10']
def mae(values, target=targets):
    return np.abs(np.asarray(values)-target).mean(axis=-1)
np.testing.assert_allclose(screen.mae, mae(screen[pred]))
np.testing.assert_allclose(screen.movie_mae, mae(screen[['movie_'+v for v in pred]]))
screen['marker_mae'] = mae(screen[pred], summary['mean'].to_numpy())
# Re-rank only. The eight local candidates were optimised for the original target and observer.
ranked = []
for (fam, mode), a in screen.groupby(['family','mode']):
    grid = a[a.stage=='grid']
    assert len(a)==33 and len(grid)==25
    for rule, d, loss in [('arrival_text_all',a,'mae'), ('arrival_markers_all',a,'marker_mae'),
                          ('full_movie_text_grid',grid,'movie_mae'),('arrival_text_grid',grid,'mae')]:
        row = d.loc[d[loss].idxmin()]
        ranked.append(dict(family=fam,mode=mode,criterion=rule,candidates=len(d),key=row.key,
                           p=row.p,k=row.k,training_mae=row[loss],arrival_text_winner=int(row.selected)))
save('training_rerank', ranked)

def by_arm(z,fam,mode):
    return z[(z.family==fam)&(z['mode']==mode)]
def eval_test(a):
    v=a.groupby('dose').v2024_arrival.mean().loc[[1000,3000,10000]]
    return mae(v)
loo, pairs, observer = [], [], []
for motor, f_on, f_off in arms:
    dat = test[test.radius==40]
    for leave in [None,*range(245,253)]:
        d = dat[dat.group!=leave] if leave is not None else dat
        on, off = eval_test(by_arm(d,f_on,'on')), eval_test(by_arm(d,f_off,'off'))
        loo.append(dict(motor=motor,omit=leave or 'none',mae_on=on,mae_off=off,gap=off-on,
                        within_020=int(abs(off-on)<=.020)))
    for kind,d in [('original',test),('additional',fresh)]:
        z=d.query('radius==60 and dose==10000')
        a,b = [by_arm(z,f,m).set_index('group').sort_index() for f,m in [(f_on,'on'),(f_off,'off')]]
        assert a.index.equals(b.index) and a.index.is_unique and len(a)==8
        for g in a.index:
            pairs.append(dict(motor=motor,sample=kind,group=g,rmst_on=a.at[g,'rmst60'],rmst_off=b.at[g,'rmst60'],
                              delay_off_minus_on=b.at[g,'rmst60']-a.at[g,'rmst60'],
                              advance_on_minus_off=a.at[g,'advance']-b.at[g,'advance'],
                              joint_on=a.at[g,'joint60'],joint_off=b.at[g,'joint60']))
        if kind=='original':
            for mode,m in [('on',a),('off',b)]:
                t = by_arm(dat, f_on if mode=='on' else f_off, mode)
                v3 = t[t.dose==3000].v2024_arrival.mean()
                observer.append(dict(motor=motor,mode=mode,v3_40=v3,residual_to_markers=v3-summary.loc[3,'mean'],
                    arrival_40_mae=eval_test(t),movie_40_mae=mae(t.groupby('dose').v2024_movie.mean()),
                    early10_all_60=m.early.mean(),arrival_60=m.v2024_arrival.mean(),movie_60=m.v2024_movie.mean()))
save('leave_one_preparation_out',loo)
save('paired_refits',pairs)
save('observer_check',observer)
assert all(r['delay_off_minus_on']>0 and r['advance_on_minus_off']>0 for r in pairs)

# Frame zero. Reproduce the length draws before clearance from the seed, without running the simulator.
with np.load(raw/'priority60/tracks/pause11_on_10000.npz', allow_pickle=False) as z:
    groups, radii = z['groups'], z['radii']
    x = z['tips'][:,0].reshape(len(groups),len(radii),8,6,2)
    assert list(groups)==list(range(245,253))
angles = np.arange(8)*2*np.pi/8
centres = np.column_stack([np.cos(angles),np.sin(angles)])
draw = np.array([np.maximum(25+3*np.random.default_rng(70000+int(g)).standard_normal((8,6)),5) for g in groups])
geometry = []
for j,r in enumerate(radii):
    ell = np.linalg.norm(x[:,j]-r*centres[:,None,:],axis=-1)
    assert (ell-draw).max()<1e-8
    h = np.linalg.norm(x[:,j],axis=-1).min(axis=-1)
    geometry.append(dict(radius=r,mean_length=ell.mean(),truncated=(ell<draw-1e-8).sum(),
                         shafts=ell.size,mean_nearest_distance=h.mean(),min_distance=h.min(),
                         contact_at_zero=(h<=2).sum(),cells=h.size))
save('geometry',geometry)

# Rank the fixed randomly favoured tip using initial coordinates only. No pooling across motors.
bc = read('budget_cells')
bp = read('budget_preparations')
ranks, matched = [], []
for key,motor in motors.items():
    with np.load(raw/'leader_budget'/(key+'.npz'),allow_pickle=False) as z:
        j=list(z['radii']).index(60)
        assert np.array_equal(z['groups'],groups) and np.array_equal(z['radii'],radii)
        ii=list(z['arms']).index('random')
        ix=slice(j,None,len(radii))
        paths = z['tips'][:,ix]
        np.testing.assert_allclose(paths[:,:,0], np.repeat(x[None,:,j],len(paths),axis=0), atol=1e-10)
        d = np.linalg.norm(paths[ii],axis=-1)
        chosen=z['ranks'][ii,ix,0].astype(int)
        np.testing.assert_array_equal(chosen, np.array([np.random.default_rng([972347,int(g)]).integers(0,6,8) for g in groups]))
        assert np.all(np.diff(np.sort(d[:,0],axis=-1),axis=-1)>0)
        order = np.argsort(np.argsort(d[:,0],axis=-1),axis=-1)+1
        arrival = np.where(d<=2,np.arange(d.shape[1])[None,:,None,None],721).min(axis=1)
        random = bc.query("radius==60 and mode=='random' and key==@key").set_index(['group','cell'])
        for i,g in enumerate(groups):
            for c in range(8):
                tip=chosen[i,c]
                first=arrival[i,c].min()
                e=int(first<=720)
                report=random.loc[g,c+1]
                assert report.random_index==tip and report.event==e and abs(report.minutes-min(first,720)/12)<1e-8
                ranks.append(dict(motor=motor,group=g,cell=c+1,tip_zero_based=tip,rank=order[i,c,tip],
                                  distance=d[i,0,c,tip],arrived=e,protected_first=int(e and arrival[i,c,tip]==first)))
        # Independently reconstruct 20 s chord lengths, nearest-tip advance and 60 min restricted times.
        native=np.linalg.norm(np.diff(paths,axis=2),axis=-1).sum(axis=-1)
        assert np.ptp(native,axis=0).max()<1e-9
        for a,mode in enumerate(z['arms']):
            dist=np.linalg.norm(paths[a],axis=-1).min(axis=-1)
            t=np.where(dist<=2,np.arange(721)[None,:,None],721).min(axis=1)
            v=np.linalg.norm(np.diff(paths[a,:,:121:4],axis=1),axis=-1).sum(axis=1).mean(axis=(1,2))/10
            advance=(dist[:,0]-dist[:,120]).mean(axis=1)
            b=bp.query('radius==60 and key==@key and mode==@mode').sort_values('group')
            np.testing.assert_allclose(v,b.early)
            np.testing.assert_allclose(advance,b.advance)
            np.testing.assert_allclose(np.minimum(t,720).mean(axis=1)/12,b.rmst60)
            matched.append(dict(motor=motor,rule=mode,speed_20s=v.mean(),advance_10min=advance.mean(),
                                first_min=t.min()/12 if t.min()<=720 else np.nan,
                                rmst60=b.rmst60.mean(),arrivals=int((t<=720).sum()),
                                joint_count=b.joint60.sum(),max_path_difference=np.ptp(native,axis=0).max()))
save('matched',matched)
save('random_cells',ranks)
df=pd.DataFrame(ranks)
assert df.groupby(['group','cell'])['rank'].nunique().max()==1
save('random_by_rank',df.groupby(['motor','rank']).agg(cells=('arrived','size'),arrived=('arrived','sum'),
                                                       protected_first=('protected_first','sum')).reset_index())
# Post hoc challenge. Does the gap exist even at low dose? Does the endpoint definition matter?
# Apply different contact radii only to saved paths, without changing the field or the dynamics.
threshold, dose_pairs = [], []
for key, sub in test.query("radius==60").groupby('key'):
    for dose, pieces in sub.groupby('dose'):
        with np.load(raw/'leader_refit'/'tracks'/(key+'_'+str(dose)+'.npz'),allow_pickle=False) as z:
            assert list(z['groups'])==list(groups)
            picks=slice(list(z['radii']).index(60),None,len(z['radii']))
            d=np.linalg.norm(z['tips'][picks],axis=-1).min(axis=-1)
            for cut in (1.,2.,3.,5.):
                t=np.where(d<=cut,np.arange(721)[None,:,None],721).min(axis=1)
                rmst=np.minimum(t,720).mean(axis=1)/12
                joint=(d<=cut).all(axis=-1).any(axis=1)
                if cut==2.:
                    np.testing.assert_allclose(rmst,pieces.sort_values('group').rmst60)
                    np.testing.assert_array_equal(joint,pieces.sort_values('group').joint60)
                for i,g in enumerate(groups):
                    threshold.append(dict(key=key,family=pieces.family.iloc[0],mode=pieces['mode'].iloc[0],
                                          group=g,dose=dose,cut=cut,rmst=rmst[i],joint=int(joint[i]),
                                          hit=int((t[i]<=720).sum())))
z=pd.DataFrame(threshold)
for motor,f_on,f_off in arms:
    for cut,b in z.groupby('cut'):
        times=[]
        for f,m in [(f_on,'on'),(f_off,'off')]:
            times.append(by_arm(b,f,m).pivot(index='group',columns='dose',values='rmst'))
        on,off=times
        diff=off-on
        for g in groups:
            dose_pairs.append(dict(motor=motor,contact_radius=cut,group=g,
                              delay_1=diff.loc[g,1000],delay_3=diff.loc[g,3000],delay_10=diff.loc[g,10000],
                              excess_delay_10_vs_1=diff.loc[g,10000]-diff.loc[g,1000],
                              on_10_minus_1=on.loc[g,10000]-on.loc[g,1000],
                              off_10_minus_1=off.loc[g,10000]-off.loc[g,1000]))
save('dose_pairs',dose_pairs)
save('threshold',threshold)
print(pd.DataFrame(dose_pairs).groupby(['motor','contact_radius']).agg(
      avg_1=('delay_1','mean'),avg_10=('delay_10','mean'),min_10=('delay_10','min'),
      excess=('excess_delay_10_vs_1','mean'),min_excess=('excess_delay_10_vs_1','min')).round(3).to_string())

# The two equal missing points are a hypothetical arithmetic reconciliation, not observed data.
vals=markers.loc[markers.dose_mM==3,'value'].to_numpy()
missing=(26*targets[1]-vals.sum())/2
augmented=np.r_[vals,missing,missing]
save('marker_scenario',[dict(n_visible=len(vals),hypothetical_each=missing,sd_augmented=augmented.std(ddof=1),
                             sem_augmented=augmented.std(ddof=1)/np.sqrt(26))])
print('Verified. Post hoc diagnostic tables saved in',out)

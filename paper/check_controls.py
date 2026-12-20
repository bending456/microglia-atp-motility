"""Validate the refits and equal-path summary tables in the figure archive."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
def read(n):
    return pd.read_csv(ROOT/'source_data'/(n+'.csv'))

def close(a,b,tol=1.e-8):
    np.testing.assert_allclose(a,b,atol=tol,rtol=0)

def check():
    target=np.array([1.54,1.22,.97])
    screen=read('refit_screen')
    train=read('refit_training')
    test=read('refit_preparations')
    speed=read('refit_speed')
    assert len(train)==1980 and len(screen)==165 and len(test)==360
    assert set(train.group)==set(range(241,245)) and set(test.group)==set(range(245,253))
    assert set(train.radius)=={40} and set(test.radius)=={25,40,50,55,60}
    assert screen.groupby(['family','mode']).size().eq(33).all()
    winners=screen[screen.selected==1]
    assert set(winners.key)==set(test.key)==set(screen.loc[screen.groupby(['family','mode']).mae.idxmin(),'key'])
    assert read('refit_original_27').max_abs.max()<1.e-10
    for tab,source in [(screen,train),(speed,test)]:
        for rec in tab.itertuples():
            d=source[(source.key==rec.key)&(source.radius==rec.radius)]
            assert len(d)==(12 if tab is screen else 24)
            for rule,pre in [('arrival',''),('movie','movie_')]:
                v=d.groupby('dose')['v2024_'+rule].mean().loc[[1000,3000,10000]].values
                close(v,[getattr(rec,pre+k) for k in ['v1','v3','v10']])
                close(np.mean(np.abs(v-target)),getattr(rec,pre+'mae'))
    signed=read('refit_signed')
    close(signed.prediction-signed.target,signed.residual)
    assert len(signed)==30
    comparisons=read('refit_comparisons').query('dose==10000 and radius==60')
    for c in comparisons.itertuples():
        off='slow' if c.family=='spare' else c.family
        a=test.query('family==@c.family and mode=="on" and radius==60 and dose==10000').set_index('group')
        b=test.query('family==@off and mode=="off" and radius==60 and dose==10000').set_index('group')
        delay=b.rmst60-a.rmst60
        assert len(delay)==8 and (delay>0).all()
        close([delay.mean(),delay.min(),delay.max()],[c.delay,c.minimum,c.maximum])
        x=speed[(speed.family==c.family)&(speed['mode']=='on')&(speed.radius==40)].mae.item()
        y=speed[(speed.family==off)&(speed['mode']=='off')&(speed.radius==40)].mae.item()
        close(abs(y-x),c.gap)
        assert bool(c.matched40)==(abs(y-x)<=.02)==(c.family!='spare')
    alt=read('refit_alternatives')
    assert set(alt.key)==set(screen.loc[screen.mae<=.02+screen.groupby(['family','mode']).mae.transform('min'),'key'])
    assert len(alt)==8
    assert alt.groupby(['family','mode']).joint60.nunique().eq(1).all()
    fresh=read('refit_fresh_preparations')
    assert len(fresh)==40 and set(fresh.group)==set(range(253,261))
    assert read('refit_fresh_paired').positive.eq(8).all()
    for x in (train,test,read('refit_alternatives_preparations'),fresh,read('budget_preparations')):
        assert x.min_adp.min()>0 and x.geometry_violations.max()==0 and x.cap_excess.max()<1.e-7
        assert x.vmax.max()<=10+1.e-7
    for pref in ('budget','refit'):
        cells=read(pref+'_cells');p=read(pref+'_preparations')
        k=['key','mode','radius','dose','group']
        assert not cells.duplicated(k+['cell']).any() and len(cells)==8*len(p)
        g=cells.groupby(k)
        assert g.size().eq(8).all() and cells.minutes[cells.event==0].eq(60).all()
        close(g.minutes.mean().values,p.set_index(k).sort_index().rmst60.values)
        close(g.event.sum().values,p.set_index(k).sort_index().hit60.values)
        assert (p.joint60<=p.hit60/8).all()
        q=read(pref+'_summary').set_index(k[:-1]).sort_index()
        z=p.groupby(k[:-1])
        assert z.size().eq(8).all()
        close(q.rmst60,z.rmst60.mean())
        close(q.joint60,z.joint60.sum())
        close(q.hit60,z.hit60.sum())
    bp=read('budget_preparations')
    assert len(bp)==480 and bp.path_error.max()<2e-13 and bp.cumulative_error.max()<2.e-12
    assert bp.disabled_vmax.max()<1e-7
    b=read('budget_cells').groupby(['key','radius','group','cell']).path_um
    assert b.size().eq(4).all() and (b.max()-b.min()).max()<1.e-7
    s=read('budget_sensitivity_cells')
    assert len(s)==576 and s.step_error.max()<2.e-13
    close(s.control_rmst-s.signal_rmst,s.delta_rmst)
    assert (s.signal_wins+s.control_wins+s.tied_hit+s.neither).eq(1).all()
    close(s.groupby(['key','mode']).delta_rmst.mean(),read('budget_sensitivity').set_index(['key','mode']).sort_index().delta_rmst)
    for f in ['dose_by_preparation','probability_check','endpoints']:
        t=read(f)
        if f=='dose_by_preparation':
            assert len(t)==96 and t.first_min.min()==9.5
        elif f=='probability_check':
            assert len(t)==56 and t.P_row_error.max()<4e-12 and t.forward_backward_spread.max()<4e-16
        else:assert (t.cell_restricted<=t.joint_restricted+1.e-7).all()
    print('Verified score selection, test and sensitivity cohorts, contact times, matched travel and receptor checks.')

if __name__=='__main__':
    check()


"""Repeated units stay within preparations. Exact moments over all k-subsets of responders."""
import csv
import itertools
from pathlib import Path
import numpy as np
from directed_limits_tails import steps
from directed_limits_observer import observe
from kinematics_observer import weights
from physical_focal import OUT, DOSES, save
from physical_motor import PANEL

TARGET = {2019: (np.array([1.5,2.7,5.3]),np.array([.05,.04,.14])*np.sqrt([10,39,10])),
          2024: (np.array([1.54,1.22,.97]),np.array([.12,.10,.06])*np.sqrt([12,26,29]))}
LESION = np.array([.43,.15,.045,.01])


def path_metrics(tips,year,stop,minutes=None):
    """Per-tip speed, radial advance and elapsed minutes under each endpoint."""
    stride = 6 if year==2019 else 4
    frames = (minutes or (20 if year==2019 else 30))*12
    xy = tips[:frames+1:stride]
    r = np.linalg.norm(xy,axis=-1)
    n = np.full((8,6),len(xy)-1)
    if stop:
        hit = r<=2
        n = np.where(hit.any(0),hit.argmax(0),n)
    use = np.arange(len(xy)-1)[:,None,None]<n
    elapsed = np.maximum(1,n)*stride/12
    speed = (np.linalg.norm(np.diff(xy,axis=0),axis=-1)*use).sum(0)/elapsed
    advance = r[0]-r[(n,*np.indices(n.shape))]
    keep = (n>0)&(advance>0)&(r[0]>2)
    w,_ = weights(keep,year)
    return speed,advance/elapsed,elapsed,w


def sampling_moments(v,w,year,mode='main'):
    """1 vote per qualifying unit. Conditional means and variances for simple random draws."""
    width = 48 if year==2019 else 6
    rows = []
    for a,b in zip(v.reshape(-1,width),w.reshape(-1,width),strict=True):
        x = a[b>0]
        if len(x)<3:
            continue
        max_k = min(len(x),8 if year==2019 else 5)
        ks = {'main':range(3,max_k+1) if year==2019 else [3],
              'few':[3],'many':[max_k],'all':[len(x)]}[mode]
        rows.append([x.mean(),x.var(ddof=1)*np.mean(1./np.asarray(ks)-1./len(x))])
    if not rows:
        raise ValueError('no eligible observer units')
    m,s = np.array(rows).T
    return m.mean(),s.mean()+m.var(),len(m)


def group_obs(x,year,stop,mins=None):
    v,r,t,w = path_metrics(x,year,stop,mins)
    mean,var,n = sampling_moments(v,w,year)
    if mins is None:
        ref = observe(x,year,stop,10.)
        np.testing.assert_allclose([mean,(w*r).sum()],[ref['path'],ref['radial']],atol=1.e-9)
    return dict(mean=mean,var=var,units=n,radial=(w*r).sum(),minutes=(w*t).sum(),
                time_weighted=(v*t*w).sum()/(t*w).sum(),
                few=sampling_moments(v,w,year,'few')[1],many=sampling_moments(v,w,year,'many')[1],
                all_var=sampling_moments(v,w,year,'all')[1])


def aggregate(rows):
    means = np.array([a['mean'] for a in rows])
    def avg(k):
        return float(np.mean([a[k] for a in rows]))
    def sd(k):
        return np.sqrt(means.var()+avg(k))
    return dict(pred=means.mean(),sd=sd('var'),sd3=sd('few'),sdmax=sd('many'),
                sd_all=sd('all_var'),prep_sd=means.std(ddof=1),
                radial=avg('radial'),time_weighted=avg('time_weighted'),
                minutes=avg('minutes'),units=avg('units'))


def read(name,groups,wide=False):
    root = OUT/('wide' if wide else 'screen')
    paths = []
    for g in groups:
        with np.load(root/f'{name}_{g}.npz') as z:
            assert z['name'].item()==name and int(z['group'])==g
            paths.append([z[f't{d}'] for d in DOSES])
    return list(zip(*paths,strict=True))


def scores(name,groups,wide=False):
    paths = read(name,groups,wide)
    inward = np.concatenate([steps(t)[2] for t in paths[-1]])
    tails = np.array([(inward>k+1.e-8).mean() for k in (4,6,8,10)])
    for year in TARGET:
        rows = [aggregate([group_obs(x,year,True) for x in d]) for d in paths]
        means,sigmas = [np.array([o[k] for o in rows]) for k in ('pred','sd')]
        target,spread = TARGET[year]
        score = (means-target)**2+(sigmas-spread)**2
        out = dict(name=name,year=year,groups=len(groups),rmse=np.sqrt(score.mean()),
                   mae=abs(means-target).mean(),sd_mae=abs(sigmas-spread).mean(),
                   median=np.median(inward),cdf_rms=np.sqrt(np.mean((tails-LESION)**2)),
                   **dict(zip(['over4','over6','over8','over10'],tails)))
        for i,k in enumerate((1,3,10)):
            out.update({f'v{k}':means[i],f'sd{k}':sigmas[i],f'err2_{k}':score[i]})
        yield out


def screen(names,groups,file=None):
    rows = [r for name in names for r in scores(name,groups)]
    if file:
        save(OUT/file,rows)
    for year in TARGET:
        options = sorted((o for o in rows if o['year']==year),key=lambda o:o['rmse'])
        for r in options[:10]:
            print(year, r['name'], ' '.join(f'{r[k]:.3f}' for k in
                   ('rmse','v1','v3','v10','sd1','sd3','sd10','median','over4','over6','over8')))
    return rows


if __name__=='__main__':
    base = [n for n in PANEL if n not in ('balance','slow','reserve','steady','advance','settle')]
    screen(base[:24],range(201,205),'preliminary.csv')
    screen(base,range(201,205),'screening.csv')

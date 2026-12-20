"""v0.8 descriptive checks of stochastic averaging. No fitting or new trajectories."""
import csv
import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm

from audit_markov import ROOT, save, require, channels
from migration_model import tip_speed_params

ARCHIVE = ROOT / "results" / "receptor"


def read(name):
    with (ARCHIVE/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def finite_gi(q,p,on,off,n):
    """Mean stationary Gi driven by the mean of n independent receptor signals.

    For H=1-Gi, H'=off-(off+mean(on))*H. Integrate the stationary solution
    from the past. Independence factors the exponential survival term into
    n identical terms. The killed generator for one term is Q-diag(on)/n.
    """
    require(isinstance(n,int) and n>0 and off>0 and np.all(on>=0),"Invalid inputs")
    tilted = q - np.diag(on)/n
    def survival(u):
        one = (p @ expm((u/off)*tilted)).sum()
        return np.exp(-u)*one**n
    # u=off*t. The omitted tail is bounded by exp(-40).
    value, error = quad(survival,0.,40.,epsabs=2e-10,epsrel=2e-10)
    require(error<1e-8 and 0<=value<=1,"Unreliable Gi integral")
    return 1.-value


def gi_example():
    """A stochastic four-state receptor driving a continuous Gi fraction.

    Stationary joint moments of receptor indicators and Gi close exactly for a
    single receptor. This is a limiting example, not an abundance estimate.
    """
    ch = channels()["P2Y12"]
    mp = tip_speed_params()
    rows = []
    for dose in (.1, 1., 10., 63.77):
        a = dose*1e-6
        q = ch.Q(a)
        p = ch.steady_state(a)
        ra = ch.idx["RA"]
        rate = mp.kGi*mp.w_p2y12
        off = mp.kGioff
        on = np.zeros(len(p))
        on[ra] = rate
        # m[i] = E[Gi * 1{receptor state i}]. Markov transitions preserve Gi.
        m = np.linalg.solve(np.diag(on+off)-q.T, on*p)
        require(np.all((m>=0)&(m<=p)), "Invalid joint moments")
        np.testing.assert_allclose(m@q + on*(p-m)-off*m, 0., atol=1e-12)
        g = m.sum()
        det = rate*p[ra]/(rate*p[ra]+off)
        cov = m[ra] - p[ra]*g
        np.testing.assert_allclose(det-g,rate*cov/(rate*p[ra]+off),atol=1e-12)
        examples = {f"Gi_N{n}":finite_gi(q,p,on,off,n) for n in (1,2,10,100,1000)}
        np.testing.assert_allclose(examples["Gi_N1"],g,atol=1e-10,rtol=0.)
        rows.append(dict(agonist_uM=dose,RA_fraction=p[ra],Gi_deterministic=det,
                         cov_active_Gi_N1=cov,**examples))
    return rows


def score_tracks(t, tips, step, duration):
    """Each eligible process stops at first sampled entry or observation cutoff."""
    keep = (t<=duration)&(t%step==0)
    np.testing.assert_array_equal(t[keep], np.arange(0,duration+step,step))
    pos = tips[keep]
    r = np.linalg.norm(pos, axis=-1)
    eligible = r[0]>2.
    entered = r<=2.
    hit = entered.any(axis=0)
    last = np.where(hit,entered.argmax(axis=0),len(r)-1)
    path = np.linalg.norm(np.diff(pos,axis=0),axis=-1).cumsum(axis=0)
    rows = []
    for cell,arm in zip(*np.where(eligible)):
        j = last[cell,arm]
        minutes = step*j/60.
        progress = r[0,cell,arm]-r[j,cell,arm]
        rows.append(dict(cell=int(cell),arm=int(arm),start_um=r[0,cell,arm],
                         minutes=minutes,arrived=int(hit[cell,arm]),inward=int(progress>0),
                         path_speed=path[j-1,cell,arm]/minutes,radial_speed=progress/minutes))
    return rows


def summarize(rows):
    groups = {c:[r for r in rows if r["cell"]==c] for c in sorted({r["cell"] for r in rows})}
    result = dict(cells=len(groups),arms=len(rows))
    for key in ("path_speed","radial_speed"):
        means = [np.mean([r[key] for r in group]) for group in groups.values()]
        result["pooled_"+key] = np.mean([r[key] for r in rows]) if rows else ""
        result["cell_mean_"+key] = np.mean(means) if means else ""
    return result


def tracks():
    ref = {(int(r["dose"]),int(r["seed"]),int(r["interval_s"])):r for r in read("tracks.csv")
           if r["model"]=="patch"}
    scores, detail = [], []
    for dose in (100,1000,3000,10000):
        for seed in (1,2,3):
            job = f"arm_main_{dose}_40_{seed}"
            with np.load(ARCHIVE/"runs"/(job+".npz"),allow_pickle=False) as run:
                require(str(run["job"])==job, "Wrong trajectory")
                t,tips = run["t"],run["tips"]
            for step,duration in ((30,1200),(20,1800)):
                meta = dict(source_uM=dose,seed=seed,interval_s=step,horizon_s=duration)
                arms = score_tracks(t,tips,step,duration)
                detail.extend(dict(**meta,**r) for r in arms)
                saved = ref[dose,seed,step]
                require(len(arms)==int(saved["n_eligible"]), "Eligibility mismatch")
                for rule in ("all","inward","arrived"):
                    part = [r for r in arms if rule=="all" or r[rule]]
                    stats = summarize(part)
                    if rule=="arrived":
                        require(stats["arms"]==int(saved["arrived"]), "Arrival mismatch")
                        for key in ("path_speed","radial_speed"):
                            np.testing.assert_allclose(stats["pooled_"+key],float(saved[key]),atol=1e-12,rtol=0.)
                    scores.append(dict(**meta,selection=rule,**stats))
    return detail,scores


def contact():
    # Radii are fixed design points repeated for each seed.
    records = read("holdout.csv")
    result = []
    for seed in range(14,20):
        for tau in (0,30):
            part = [r for r in records if int(r["dose"])==10000 and float(r["ratio"])==.30
                    and int(r["tau"])==tau and int(r["seed"])==seed]
            require(sorted(int(r["radius"]) for r in part)==list(range(25,61,5)), "Radius mismatch")
            result.append(dict(seed=seed,tau_s=tau,n_radii=len(part),
                               ever_full=sum(int(r["peak"])==8 for r in part),
                               late_cells=np.mean([float(r["late"]) for r in part]),
                               late_full_fraction=np.mean([float(r["late_full"]) for r in part])))
    return result


def by_condition(scores):
    """Give each simulation equal weight after averaging the selected cells."""
    keys = ("source_uM","interval_s","horizon_s","selection")
    groups = {}
    for r in scores:
        groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    result = []
    for key, part in groups.items():
        require(sorted(r["seed"] for r in part)==[1,2,3],"Missing matched seeds")
        row = dict(zip(keys,key),runs=len(part),arms=sum(r["arms"] for r in part),
                   cells=sum(r["cells"] for r in part))
        for field in ("cell_mean_radial_speed","cell_mean_path_speed","pooled_radial_speed","pooled_path_speed"):
            require(all(r[field]!="" for r in part),"No eligible tracks in one run")
            z = [r[field] for r in part]
            row[field] = np.mean(z)
            row[field+"_run_sd"] = np.std(z,ddof=1)
        result.append(row)
    return result


def tissue():
    records = [r for r in read("wall.csv") if r["model"]=="average" and
               r["minutes"]=="180" and r["group"]=="all"]
    keys = sorted({(int(r["map"]),int(r["seed"])) for r in records})
    require(len(keys)==8 and len(records)==16, "Incomplete wall experiment")
    results = []
    for m,s in keys:
        row = dict(map=m,seed=s)
        for mode in ("intact","block"):
            v, = [r for r in records if (int(r["map"]),int(r["seed"]),r["mode"])==(m,s,mode)]
            with np.load(ARCHIVE/"runs"/f"avg_{m}_{s}_{mode}.npz",allow_pickle=False) as f:
                x = f["soma"][:,:,0]
                dx = x[-1]-x[0]
                require(f["t"][-1]==10800 and len(dx)==40, "Wall design mismatch")
            np.testing.assert_allclose(dx.mean(),float(v["retreat_um"]),atol=1e-12,rtol=0.)
            require((dx>0).sum()==int(v["away"]), "Count mismatch")
            row[mode+"_mean_um"] = dx.mean()
            row[mode+"_median_um"] = np.median(dx)
            row[mode+"_away_of_40"] = int((dx>0).sum())
        row["paired_um"] = row["intact_mean_um"]-row["block_mean_um"]
        results.append(row)
    return results


if __name__=="__main__":
    detail,scores = tracks()
    for name,rows in [("gi_moments",gi_example()),("process_tracks",detail),("track_averages",scores),
                      ("track_by_condition",by_condition(scores)),
                      ("contact_by_seed",contact()),("wall_by_layout",tissue())]:
        save(name+".csv",rows)
        print(name,len(rows))

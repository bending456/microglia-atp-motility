"""Score virtual animals and independent BDF holdouts without treating arms as replicates."""
from collections import defaultdict
from functools import lru_cache
import csv
import numpy as np

from hierarchy_focal import (BASE, OUT, cases, design, target, validate, version,
                             factors, RADII, ANIMALS, SEEDS, DISTANCES)
from check_averaging import score_tracks

KEYS = ("dose", "radius", "tau", "varied")
METRICS = ("late", "peak_full", "late_full", "ever", "capped_min", "retained",
           "at_start", "inward", "arrived", "radial", "path", "inward_radial",
           "inward_path", "arrived_radial", "eligible3", "three_radial", "three_path")
T = np.arange(361)*5
NAN = float('nan')


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/name).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k:("" if isinstance(v,float) and np.isnan(v) else v)
                             for k,v in row.items()})


def group(rows, *keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return groups


def mean(values):
    finite = [x for x in values if np.isfinite(x)]
    return float(np.mean(finite)) if finite else NAN


def avg(rows, key):
    return mean([r[key] for r in rows])


def contacts(tips):
    """All tips observed every 5 s. Include initial contacts and later departures."""
    present = np.linalg.norm(tips,axis=-1).min(-1)<=2.
    count = present.sum(1)
    late = present[-120:]
    first = np.where(present.any(0), present.argmax(0)*5/60, 30.)
    return dict(late=count[-120:].mean(), peak_full=int(count.max()==8),
                late_full=(count[-120:]==8).mean()), [
        dict(at_start=int(present[0,i]),ever=int(present[:,i].any()),
             capped_min=first[i],retained=late[:,i].mean()) for i in range(8)]


def arm_summary(arms):
    inward = [r for r in arms if r["inward"]]
    arrived = [r for r in arms if r["arrived"]]
    # Mean of a uniformly selected subset of three has the same expectation.
    three = inward if len(inward)>=3 else []
    return dict(eligible=len(arms), eligible3=int(bool(three)),
                inward=avg(arms,"inward"),arrived=avg(arms,"arrived"),
                radial=avg(arms,"radial_speed"),path=avg(arms,"path_speed"),
                inward_radial=avg(inward,"radial_speed"),inward_path=avg(inward,"path_speed"),
                arrived_radial=avg(arrived,"radial_speed"),
                three_radial=avg(three,"radial_speed"),three_path=avg(three,"path_speed"))


def observed_2019(tips, stop):
    """One movie per slice. Responders weighted equally across processes."""
    if stop:
        arms = score_tracks(T,tips,30,1200)
    else:
        x = tips[:241:6]
        r = np.linalg.norm(x,axis=-1)
        path = np.linalg.norm(np.diff(x,axis=0),axis=-1).sum(axis=0)
        arms = [dict(inward=int(r[0,i,j]>r[-1,i,j]),
                     radial_speed=(r[0,i,j]-r[-1,i,j])/20.,path_speed=path[i,j]/20.)
                for i,j in zip(*np.where(r[0]>2.))]
    positive = [a for a in arms if a["inward"]]
    selected = positive if len(positive)>=3 else []
    return dict(qualified=int(bool(selected)), radial=avg(selected,"radial_speed"),
                path=avg(selected,"path_speed"))


def score(tips, info, expression):
    validate(tips,info['radius'])
    summary, cells = contacts(tips)
    arms = score_tracks(T,tips,20,1800)
    by_cell = group(arms, "cell")
    detail = []
    for i, c in enumerate(cells):
        detail.append(dict(**info,cell=i,e12=expression[i],**c,**arm_summary(by_cell[i,])))
    for k in METRICS:
        if k not in summary:
            summary[k] = avg(detail,k)
    return dict(**info,**summary),detail,arms


def local():
    for job in design():
        animal, section, repeat, initial, seed = job
        a,s,c = factors(animal,section)
        with np.load(target(job),allow_pickle=False) as data:
            if str(data["version"])!=version() or not np.array_equal(data["design"],job):
                raise ValueError("inconsistent run identity")
            for dose,tau,varied,radii in cases():
                for radius in radii:
                    info = dict(animal=animal,section=section,repeat=repeat,seed=seed,
                                dose=dose,radius=radius,tau=tau,varied=varied)
                    yield data[f't{dose}_{tau}_{varied}_{radius}'],info,(a*s*c if varied else np.ones(8))


def remote():
    from hierarchy_remote import remote_runs
    for seed,radius,tau,tips in remote_runs():
        yield tips,dict(seed=seed,dose=10000,radius=radius,tau=tau,varied=0),np.ones(8)


def reduce_levels(rows, key):
    """Equal repeat means within section, sections within animal. Omit empty levels."""
    if "animal" not in rows[0]:
        return {r["seed"]:r[key] for r in rows}
    result = {}
    for (animal,), parts in sorted(group(rows,"animal").items()):
        result[animal] = mean([avg(r,key) for r in group(parts,"section").values()])
    return result


@lru_cache(None)
def indices(n):
    return np.random.default_rng(77803).integers(0,n,(10000,n))


def stats(v):
    x = np.asarray(v,dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    lo,hi = np.percentile(x[indices(n)].mean(1),[2.5,97.5]) if n>=2 else (NAN,NAN)
    return dict(n=n,mean=mean(x),sd=x.std(ddof=1) if n>1 else NAN,
                bootstrap_low=lo,bootstrap_high=hi)


def contrasts(table, radii=RADII):
    """Average across preselected distances before sampling independent outer units."""
    for varied in (0,1):
        for radius in (0,*radii):
            rs = radii if radius==0 else [radius]
            for k in ('late','peak_full','late_full','capped_min','inward','radial'):
                modes = [(10000,r,tau,varied,k) for r in rs for tau in (0,30)]
                if any(m not in table for m in modes):
                    continue
                if any(sorted(table[m]) != sorted(table[modes[0]]) for m in modes):
                    raise ValueError("unpaired conditions")
                by_mode = [np.array([[table[m][i] for i in sorted(table[m])] for m in modes[j::2]]).mean(0)
                           for j in (0,1)]
                d = by_mode[1]-by_mode[0]
                yield dict(varied=varied,radius=radius,metric=k,instant=by_mode[0].mean(),
                           filtered=by_mode[1].mean(),positive=int((d>0).sum()),**stats(d))


def decompose(values):
    """Empirical variance of balanced animal x slice x cell x repeat observations."""
    x = np.asarray(values)
    if x.ndim!=4 or not np.isfinite(x).all():
        raise ValueError("need complete balanced observations")
    v = {}
    for level in ("repeat","cell","section","animal"):
        v[level] = x.var(axis=-1).mean()
        x = x.mean(axis=-1)
    np.testing.assert_allclose(sum(v.values()),np.var(values),rtol=1.e-9,atol=1.e-14)
    return v


def decomposition(cells):
    for ids,part in sorted(group(cells,*KEYS).items()):
        rows = sorted(part,key=lambda c:(c["animal"],c["section"],c["cell"],c["repeat"]))
        for metric in ("retained","radial","inward","capped_min"):
            x = np.array([r[metric] for r in rows]).reshape(ANIMALS,2,8,2)
            yield dict(**dict(zip(KEYS,ids)),metric=metric,total=x.var(),**decompose(x))


def evidence():
    folder = BASE/"results/validation/migration"
    for filename in ("hippocampus", "apoe"):
        with (folder/f"{filename}.csv").open(encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if not row["reported_um_min"] or float(row["r0_um"])!=40:
                    continue
                if filename=="apoe" and (row["region"],row["APOE"])!=("CA1","E3"):
                    continue
                yield (2019 if filename=="hippocampus" else 2024,
                       int(float(row["pipette_ATP_uM"])),float(row["reported_um_min"]),
                       float(row["reported_sem"]))


def compare_studies(protocol):
    by_dose = group(protocol,"year","dose","varied","stop")
    for year,dose,ref,sem in evidence():
        for varied in (0,1):
            for stop in ((1,) if year==2024 else (0,1)):
                movies = by_dose[year,dose,varied,stop]
                if not movies:
                    raise ValueError("missing study comparison")
                for metric in ("radial","path"):
                    outer = reduce_levels(movies,metric)
                    summary = stats(list(outer.values()))
                    n = sum(np.isfinite(m[metric]) for m in movies)
                    counts = [m["selected"] for m in movies]
                    total = sum(counts)
                    pooled = (sum(m[metric]*c for m,c in zip(movies,counts) if c)/total
                              if total else NAN)
                    yield dict(year=year,dose=dose,varied=varied,stop=stop,metric=metric,
                               reported=ref,reported_sem=sem,selected=total,
                               candidates=sum(m["possible"] for m in movies),movies=n,
                               pooled=pooled,error=summary["mean"]-ref,**summary)


def protocol_rows(tips,info,row,detail):
    if info["radius"]==40 and info["tau"]==30 and info["dose"]>=1000:
        yield dict(**info,year=2024,stop=1,selected=sum(c["eligible3"] for c in detail),
                   possible=len(detail),radial=row["three_radial"],path=row["three_path"])
        for stop in (0,1):
            m = observed_2019(tips,stop)
            yield dict(**info,year=2019,stop=stop,selected=m["qualified"],
                       possible=1,radial=m["radial"],path=m["path"])


def panel(stream, prefix):
    rows,cells,tracks,protocol = [],[],[],[]
    bdf = prefix=="bdf"
    for tips,info,expr in stream:
        row,detail,arms = score(tips,info,expr)
        rows.append(row)
        cells.extend(detail)
        if info["radius"]==40 or bdf:
            tracks.extend(dict(**info,**arm) for arm in arms)
        if not bdf:
            protocol.extend(protocol_rows(tips,info,row,detail))
    table,summary,units = {},[],[]
    for ids,part in sorted(group(rows,*KEYS).items()):
        labels = dict(zip(KEYS,ids))
        if len(part)!=(len(SEEDS) if bdf else ANIMALS*4):
            raise ValueError("wrong replicate count")
        for k in METRICS:
            outer = reduce_levels(part,k)
            table[(*ids,k)] = outer
            summary.append(dict(**labels,metric=k,**stats(list(outer.values()))))
        for u in outer:
            units.append(dict(**labels,unit=u,**{k:table[(*ids,k)][u] for k in METRICS}))
    expected = len(SEEDS)*len(DISTANCES)*2 if bdf else len(list(design()))*sum(
        len(radii) for *_,radii in cases())
    if len(rows)!=expected:
        raise ValueError("incomplete panel")
    for name,data in (("runs",rows),("cells",cells),("tracks",tracks),("units",units),
                      ("summary",summary),("paired",list(contrasts(table,DISTANCES if bdf else RADII)))):
        save(f"{prefix}_{name}.csv",data)
    if not bdf:
        save("variance.csv",list(decomposition(cells)))
        save("observations.csv",protocol)
        save("comparison.csv",list(compare_studies(protocol)))
        save("expression.csv",[dict(animal=i,section=s,cell=j,animal_factor=a,
             section_factor=b,cell_factor=c[j],e12=a*b*c[j])
             for i,s,r,*_ in design() if r==1 for a,b,c in [factors(i,s)] for j in range(8)])
    print(prefix,len(rows),"runs",len(cells),"cell records",flush=True)


if __name__=="__main__":
    panel(local(),"focal")
    panel(remote(),"bdf")

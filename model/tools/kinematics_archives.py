"""Measure saved six-tip trajectories only. No model or delivered code is loaded.

Run with python -B tools/kinematics_archives.py from model/ alongside the
simulation-collection inventory and original simulation-batches-hierarchy.
"""
import csv
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
COLLECTION = PROJECT/"simulation-collection"
OUT = ROOT/"results/kinematics"
PREFIX = "simulation-collection/sources/claude/original/"
PAIRS = {"exp3_dot":"Dot_cells", "exp3_preact":"Pre-activated",
         "exp3_preact_noA2A":"Pre-activated_plus_A2A_block", "exp3_ramified":"Ramified_start"}
WALL = {"runs_morpho":tuple(PAIRS.values()), "scratch_tmp":tuple(PAIRS),
        "runs_tnf":("Full_loop","TNF_blocked","TNF_made_but_inert","Uniform_P2Y12")}
THRESHOLDS = (.25, .5, 1.)
CADENCES = (5,20,30,60,120)
ZERO = 1.e-9  # µm over a full path, to ignore roundoff in fixed-arm offsets


def measure(t, positions, threshold=.5, *, source="wall"):
    """Time-weighted speeds over complete tracks. Positions end in an XY pair."""
    t = np.asarray(t, dtype=float)
    xy = np.asarray(positions, dtype=float)
    if (t.ndim != 1 or len(t) < 2 or xy.ndim < 2 or xy.shape[-1] != 2 or
            not xy.size or len(t) != len(xy) or np.any(np.diff(t) <= 0.) or
            not np.isfinite(t).all() or not np.isfinite(xy).all()):
        raise ValueError("Need finite XY tracks at matching, increasing sample times")
    if not np.isfinite(threshold) or threshold <= 0.:
        raise ValueError("Use a positive speed threshold")
    xy = xy.reshape(len(t), -1, 2)
    step = np.diff(xy, axis=0)
    distance = np.linalg.norm(step, axis=-1)
    minutes = np.broadcast_to(np.diff(t)[:,None]/60., distance.shape)
    active = distance > threshold*minutes
    moving_time = minutes[active].sum()
    pairs = active[1:] & active[:-1]
    cos = None
    if pairs.any():
        dot = np.sum(step[1:][pairs]*step[:-1][pairs], axis=-1)
        cos = np.clip(dot/(distance[1:][pairs]*distance[:-1][pairs]), -1., 1.).mean()
    path = distance.sum(axis=0)
    net = np.linalg.norm(xy[-1]-xy[0], axis=-1)
    moves = path > ZERO
    straight = np.minimum(net[moves]/path[moves],1.).mean() if moves.any() else None
    if source == "wall":
        toward = xy[0,:,0] - xy[-1,:,0]
    elif source == "origin":
        toward = np.linalg.norm(xy[0],axis=1)-np.linalg.norm(xy[-1],axis=1)
    else:
        raise ValueError("Unknown source geometry")
    return dict(n_tracks=path.size, n_steps=active.size, tip_minutes=minutes.sum(),
                speed_um_min=path.sum()/minutes.sum(), threshold_um_min=threshold,
                n_active=int(active.sum()), active_minutes=moving_time,
                active_um_min=distance[active].sum()/moving_time if moving_time else None,
                pause_fraction=minutes[~active].sum()/minutes.sum(),
                n_turns=int(pairs.sum()), turn_cosine=cos,
                straight_tracks=int(moves.sum()), straightness=straight,
                toward_um=toward.mean(), toward_um_min=toward.sum()/minutes.sum(),
                toward_index=toward.sum()/path.sum() if moves.any() else None)


def sample(t, cadence):
    """Downsample starting at the first frame. Reject incomplete terminal intervals."""
    if cadence <= 0 or (t[-1]-t[0]) % cadence != 0:
        raise ValueError("Interval must span the whole record")
    expected = np.arange(t[0],t[-1]+cadence,cadence)
    idx = np.searchsorted(t, expected)
    if not np.array_equal(t[idx], expected):
        raise ValueError("Requested times absent from the archive")
    return idx


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load(path, inventory, *, focal=False):
    """Hash the same bytes read by NumPy. Extract coordinates and metadata only."""
    info = inventory[path]
    raw = (PROJECT/path).read_bytes()
    if len(raw) != int(info["bytes"]) or sha256(raw).hexdigest() != info["sha256"]:
        raise ValueError("Archive differs from the verified inventory: "+path)
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        t, tips, soma = z["t"], z["tips"], z["soma"]
        if focal:
            settings = tuple(z[key].item() for key in ("seed","radius","tau","dose","ratio"))
            expected = (8,2)
        else:
            settings = None
            expected = (len(t),40,2)
            if not (z["x"][0]==0 and z["x"][-1]==600 and z["y"][0]==0 and z["y"][-1]==400):
                raise ValueError("Unexpected tissue domain")
    n = expected[-2]
    if (soma.shape != expected or tips.shape != (len(t), n, 6, 2) or
            not np.isfinite(soma).all() or not np.isfinite(tips).all() or t.ndim != 1 or
            len(t) < 2 or t[0] != 0 or not np.isfinite(t).all() or
            not np.all(np.diff(t) == t[1]-t[0]) or t[1] <= t[0]):
        raise ValueError("Invalid time grid or coordinates: "+path)
    return t, tips, soma, settings


def compare_prefix(short, long):
    """Check all saved tip and soma coordinates against the other time series."""
    t, tips, soma = short
    u, longer, body = long
    idx = np.searchsorted(u, t)
    if idx[-1] >= len(u) or not np.array_equal(t, u[idx]):
        raise ValueError("Comparison grid is not a subset of the parent grid")
    delta = np.linalg.norm(tips-longer[idx],axis=-1)
    ds = np.linalg.norm(soma-body[idx],axis=-1)
    unequal = (delta.max((1,2))>0.) | (ds.max(1)>0.)
    return dict(exact_xy_prefix=int(not unequal.any()),
                first_diff_s=t[unequal][0] if unequal.any() else None,
                max_tip_gap_um=delta.max(), max_soma_gap_um=ds.max())


def selection():
    """All 12 Claude tip files and the 24 BDF cases selected by the hierarchy audit."""
    for group, names in WALL.items():
        folder = group if group=="scratch_tmp" else "group_migration/"+group
        for name in names:
            yield group,name,None,PREFIX+folder+"/"+name+".npz"
    holdouts = read(ROOT/"results/hierarchy/remote.csv")
    ids = {(int(r["seed"]),int(r["radius_um"]),int(r["tau_s"])):r for r in holdouts}
    if len(holdouts) != 24 or set(ids) != set(product(range(421,425),(25,40,60),(0,30))):
        raise ValueError("Incomplete or duplicated holdout case")
    for case, row in sorted(ids.items()):
        path = "simulation-batches-hierarchy/"+row["path"]
        yield "hierarchy", Path(path).stem, case, path


def collect():
    inventory = {r["project_relative_path"]:r for r in read(COLLECTION/"files.csv")}
    rows, inputs, prefixes = [], [], {}
    for group, name, case, path in selection():
        focal = case is not None
        t, tips, soma, settings = load(path, inventory, focal=focal)
        if focal:
            if settings != (*case, 10000, .30):
                raise ValueError("Incorrect focal setting: "+path)
            np.testing.assert_allclose(np.linalg.norm(soma,axis=1),case[1],rtol=0.,atol=1.e-10)
            views = {"absolute":tips}  # stationary soma, identical kinematics in either frame
            cadences = CADENCES
        else:
            views = {"absolute":tips,"soma_relative":tips-soma[:,:,None,:]}
            cadences = tuple(sorted({int(t[1]-t[0]),120}))
        meta = dict(study=group, run=name, seed=case[0] if focal else 2,
                    radius_um=case[1] if focal else None, tau_s=case[2] if focal else None,
                    source="origin" if focal else "wall", duration_min=(t[-1]-t[0])/60.,
                    saved_s=t[1]-t[0])
        entry = dict(**meta, samples=len(t), cells=tips.shape[1], arms=tips.shape[2],
                     outside_xy=None, negative_x=None, min_x_um=tips[...,0].min(),
                     soma_speed_um_min=0., parent_run=None, exact_xy_prefix=None,
                     first_diff_s=None, max_tip_gap_um=None, max_soma_gap_um=None,
                     path=path, sha256=inventory[path]["sha256"])
        if not focal:
            entry.update(outside_xy=int(((tips<0.)|(tips>[600.,400.])).any(-1).sum()),
                         negative_x=int((tips[...,0]<0.).sum()),
                         soma_speed_um_min=measure(t,soma)["speed_um_min"])
        if group == "runs_morpho" or name == "TNF_blocked":
            prefixes[name] = (t,tips,soma)
        if group == "scratch_tmp":
            entry.update(parent_run=PAIRS[name],
                         **compare_prefix((t,tips,soma),prefixes[PAIRS[name]]))
        if name == "TNF_made_but_inert":
            entry.update(parent_run="TNF_blocked",
                         **compare_prefix((t,tips,soma),prefixes["TNF_blocked"]))
        inputs.append(entry)
        for frame, xy in views.items():
            for dt in cadences:
                idx = sample(t,dt)
                for threshold in THRESHOLDS:
                    stats = measure(t[idx],xy[idx],threshold,source=meta["source"])
                    rows.append(dict(**meta, frame=frame, cadence_s=dt, **stats))
    return rows, inputs


def bdf_summary(rows):
    """Pool BDF holdouts at each cadence, with equal duration and cell counts."""
    for tau, dt, cutoff in product((0,30),CADENCES,THRESHOLDS):
        part = [r for r in rows if r["study"]=="hierarchy" and r["tau_s"]==tau and
                r["cadence_s"]==dt and r["threshold_um_min"]==cutoff]
        if len(part)!=12 or len({(r["seed"],r["radius_um"]) for r in part})!=12:
            raise ValueError("Missing or duplicate BDF case")
        def avg(key, weight):
            total = sum(r[weight] for r in part)
            return sum(r[key]*r[weight] for r in part if r[weight]) / total if total else None
        yield dict(tau_s=tau,cadence_s=dt,threshold_um_min=cutoff,runs=len(part),
                   n_tracks=sum(r["n_tracks"] for r in part),
                   n_steps=sum(r["n_steps"] for r in part), n_turns=sum(r["n_turns"] for r in part),
                   speed_um_min=avg("speed_um_min","tip_minutes"),
                   active_um_min=avg("active_um_min","active_minutes"),
                   pause_fraction=avg("pause_fraction","tip_minutes"),
                   turn_cosine=avg("turn_cosine","n_turns"),
                   straightness=avg("straightness","straight_tracks"),
                   toward_um=avg("toward_um","n_tracks"),
                   toward_um_min=avg("toward_um_min","tip_minutes"))


def save(name, data):
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT/name).open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__=="__main__":
    rows, inputs = collect()
    summary = list(bdf_summary(rows))
    save("archives.csv", rows)
    save("archives_inputs.csv", inputs)
    save("archives_bdf.csv", summary)
    print(len(inputs),"verified archives,",len(rows),"observations,",len(summary),"summaries")

"""Score one-hour tracks under the original and retrospective leadership rules.

Only coordinates enter the score. No motor assignments or ranks are used.
Run this module directly to compare against the archived pause11 scores.
"""
import csv
from pathlib import Path

import numpy as np

from emergence_metrics import score


def _speed(tips, study, stop):
    """Match the time grids, exclusions and aggregation in priority60_score.speed."""
    stride, last = (6, 240) if study == 2019 else (4, 360)
    x = tips[:last+1:stride]
    radius = np.linalg.norm(x, axis=-1)
    reached = radius <= 2.
    end = np.where(stop & reached.any(0), reached.argmax(0), len(x)-1)
    final = np.take_along_axis(radius, end[None], axis=0)[0]
    keep = (radius[0] > 2.) & (final < radius[0])
    length = np.linalg.norm(np.diff(x, axis=0), axis=-1)
    before = np.arange(len(length))[:, None, None, None] < end
    velocity = (length*before).sum(0)*(12./stride)/np.maximum(end, 1)
    if study == 2019:
        # Pool all eligible tips, requiring three in the preparation.
        n = keep.sum((1, 2))
        v = (velocity*keep).sum((1, 2))/np.maximum(n, 1)
        return np.where(n >= 3, v, np.nan), n
    # Give each cell with at least three eligible tips equal weight.
    count = keep.sum(2)
    eligible = count >= 3
    v = (velocity*keep).sum(2)/np.maximum(count, 1)
    n = eligible.sum(1)
    return np.where(n > 0, (v*eligible).sum(1)/np.maximum(n, 1), np.nan), n


def evaluate(tips, soma, groups):
    """Return one value per preparation for each outcome, in input order.

    Coordinates are relative to the source in µm. A preparation has eight
    contiguous cells. Frames start at zero and are 5 s apart through 60 min.
    Each hit count includes any contact by the given minute. Joint contact
    requires all eight cells to be present at a single frame. First times
    are in minutes and undefined without events. Restricted means include
    all cells with nonarrivals assigned the horizon.

    early is mean per-tip speed over ten minutes from 20 s sampled chords.
    path10 is mean total per-cell path over the same interval, summing all
    six tips at 5 s resolution. Both use all arms without contact censoring.
    leader_first counts unique first-arriving tips that also met the early
    sustained growth criterion. At close starts first contact can precede
    the lead window, so this is an identity comparison.
    """
    groups = np.asarray(groups)
    if (groups.ndim != 1 or groups.dtype.kind not in "iu" or not groups.size
            or len(np.unique(groups)) != len(groups)):
        raise ValueError("Expected distinct integer preparation IDs")
    n = len(groups)
    tips, soma = np.asarray(tips, float), np.asarray(soma, float)
    if tips.shape != (721, n*8, 6, 2) or soma.shape != (n*8, 2):
        raise ValueError("Expected 721 frames, eight cells per group and six tips per cell")
    growth = score(tips, soma)  # Also checks coordinates for finite values.
    x = tips.reshape(721, n, 8, 6, 2)
    radius = np.linalg.norm(x, axis=-1)
    nearest = radius.min(-1)
    hit = nearest <= 2.
    cum = np.logical_or.accumulate(hit, axis=0)
    joint = hit.all(2)
    frame = hit.argmax(0)
    arrival = np.where(cum[-1], frame/12., np.inf)
    first_tips = (np.take_along_axis(radius, frame[None, ..., None], axis=0)[0] <= 2.)
    tied = first_tips.sum(2) > 1
    leader = growth["leader"].reshape(n, 8)
    led = leader >= 0
    first_leader = (first_tips & (leader[..., None] == np.arange(6))).any(2)
    out = dict(
        early=np.linalg.norm(np.diff(x[:121:4], axis=0), axis=-1).sum(0).mean((1, 2))/10.,
        advance=(nearest[0]-nearest[120]).mean(1),
        all_advance=(radius[0]-radius[120]).mean((1, 2)),
        first=np.where(cum[-1].any(1), arrival.min(1), np.nan),
        first_joint=np.where(joint.any(0), joint.argmax(0)/12., np.nan),
        lost=(cum & ~hit).any(0).sum(1),
        lost_after30=(cum[361:] & ~hit[361:]).any(0).sum(1),
        new_losses=(hit[360:-1] & ~hit[361:]).any(0).sum(1),
        end=hit[-1].sum(1),
        hit10=cum[120].sum(1),
        path10=np.linalg.norm(np.diff(x[:121], axis=0), axis=-1).sum((0, 3)).mean(1),
        leaders=led.sum(1),
        nearest_leaders=(led & (leader == growth["nearest"].reshape(n, 8))).sum(1),
        leader_first=(first_leader & ~tied).sum(1),
        with_lead_arrived=(led & cum[-1]).sum(1),
        tied_first=tied.sum(1),
    )
    for minute in (30, 45, 60):
        k = minute*12 + 1
        out[f"hit{minute}"] = cum[k-1].sum(1)
        out[f"joint{minute}"] = joint[:k].any(0).astype(int)
        out[f"rmst{minute}"] = np.minimum(arrival, minute).mean(1)
        out[f"late{minute}"] = hit[k-120:k].sum(2).mean(0)
        out[f"late_joint{minute}"] = joint[k-120:k].mean(0)
    for study in (2019, 2024):
        for rule in ("arrival", "movie"):
            v, count = _speed(x, study, rule == "arrival")
            out[f"v{study}_{rule}"] = v
            out[f"n{study}_{rule}"] = count
    return out


def verify_archives():
    """Check every archived pause11 setting against its preparation-level CSV."""
    from run_mechanics import positions, focal

    root = Path(__file__).resolve().parents[1]/"results"/"priority60"
    with (root/"preparations.csv").open(encoding="utf8") as f:
        rows = {(r["mode"], int(r["dose"]), int(r["radius"]), int(r["group"])): r
                for r in csv.DictReader(f) if r["key"] == "pause11"}
    total, worst = len(rows), 0.
    if not total:
        raise ValueError("Missing archived scores")
    for name in sorted((root/"tracks").glob("pause11_*.npz")):
        with np.load(name, allow_pickle=False) as z:
            mode, dose = z["mode"].item(), int(z["source_uM"])
            groups, radii, xy = z["groups"], z["radii"], z["tips"]
        for j, radius in enumerate(radii):
            batch = xy[j::len(radii)].swapaxes(0, 1).reshape(721, -1, 6, 2)
            soma = np.tile(positions(radius)-focal.CENTER, (len(groups), 1))
            values = evaluate(batch, soma, groups)
            ref = [rows.pop((mode, dose, radius, group)) for group in groups]
            columns = set(values).intersection(ref[0])
            if len(columns) != 32:
                raise ValueError("Check archived score columns")
            for col in columns:
                actual = values[col]
                expected = np.array([float(r[col] or "nan") for r in ref])
                np.testing.assert_allclose(actual, expected, atol=6.e-11, rtol=0.,
                                           err_msg=f"{name.name} radius {radius} {col}")
                err = np.abs(actual-expected)
                worst = max(worst, err[np.isfinite(err)].max(initial=0.))
    if rows:
        raise ValueError(f"{len(rows)} archived rows not verified")
    print(f"{total} pause11 preparations verified on 32 metrics, worst difference {worst:.4g}")


if __name__ == "__main__":
    verify_archives()

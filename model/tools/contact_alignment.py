"""Analyze contact and uninterrupted leadership from coordinates after simulation.

Run from model/ with python -B tools/contact_alignment.py. All trajectory
indices below are 5 s samples. Contact after arrival can end, resume, or
move between arm families. A family includes one primary and any live
daughter. Dwell time uses contact at left endpoints of 5 s intervals
through minute 60. The last instant counts for arrival but adds no dwell.
"""
import csv
from collections import Counter

import numpy as np

import contact as model
from emergence_metrics import score, TOL
from membrane_compare_analysis import interval
from ramified_geometry import endpoints

CASES = ("original_on", "both", "contact")
COHORTS = (("primary", model.FIRST), ("replication", model.FRESH))
WINDOWS = (10, 20, 30)
END = 720
MISSING = END + 1
RATE = 12
TEN = RATE * 10


def write(name, rows):
    fields = dict.fromkeys(key for row in rows for key in row)
    with (model.OUT / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def first(mask):
    return int(mask.argmax()) if mask.any() else MISSING


def minutes(t):
    return t / RATE if t <= END else ""


def dwell_stats(hits, primary, daughter, t):
    """Separate occupancy by any tip, the first family and other families."""
    cell = hits.any(1)
    first_set = hits[t] if t <= END else np.zeros(6, dtype=bool)
    family = (hits & first_set).any(1)
    other = (hits & ~first_set).any(1)
    stop = t + first(~cell[t:]) if t <= END else MISSING
    seen = hits.any(0)
    departures = np.count_nonzero(cell[:-1] & ~cell[1:])
    result = dict(
        first_families="|".join(map(str, np.flatnonzero(first_set) + 1)),
        n_families_touching=int(seen.sum()),
        ever_multiple_families=int(seen.sum() >= 2),
        ever_simultaneous_families=int((hits.sum(1) >= 2).any()),
        ever_simultaneous_tips=int((primary.sum(1) + daughter.sum(1) >= 2).any()),
        ever_daughter_contact=int(daughter.any()),
        first_departure_min=minutes(stop),
        departures=departures, at60=int(cell[-1]),
        dwell_min=cell[:-1].sum() / RATE,
        simultaneous_dwell_min=(hits[:-1].sum(1) >= 2).sum() / RATE,
    )
    if t <= END:
        result.update(
            first_episode_min=(min(stop, END) - t) / RATE,
            first_family_dwell_min=family[:-1].sum() / RATE,
            other_family_dwell_min=other[:-1].sum() / RATE,
            first_family_at60=int(family[-1]),
            departed_first_family=int(not family[t:].all()),
            first_other_family_min=minutes(first(other)),
        )
        assert 0 <= result["first_episode_min"] <= result["dwell_min"] <= 60 - t/RATE + 1.e-9
    return result


def break_stats(gain, a, t, contact_at_arrival):
    """Changes are over the single step ending at first failure.

    The competing gain is the maximum over the five other primaries.
    The identity attaining that maximum need not remain fixed.
    """
    x = gain[:, a]
    y = np.delete(gain, a, axis=1).max(1)
    margin = x - y
    low = x < 5. - TOL
    narrow = margin < 2. - TOL
    lost = first((low | narrow) & (np.arange(MISSING) >= 8 * RATE))
    assert lost > TEN
    out = dict(
        leader_family_arrived_first=int(contact_at_arrival[a]) if t <= END else "",
        first_break_min=minutes(lost), first_break_relative="maintained",
        mode="maintained", rule="maintained",
        lead_through_contact=int(lost > t) if TEN <= t <= END else "",
    )
    for h in WINDOWS:
        j = t + h * RATE
        if t >= TEN and j <= END:
            out[f"lead_through_{h}_after_contact"] = int(lost > j)
            out[f"leader_growth_{h}_um"] = x[j] - x[t]
            out[f"competitor_growth_{h}_um"] = y[j] - y[t]
            out[f"margin_change_{h}_um"] = margin[j] - margin[t]
    if lost <= END:
        dx = x[lost] - x[lost - 1]
        dy = y[lost] - y[lost - 1]
        out.update(
            first_break_relative=("no_contact" if t > END else "before" if lost < t
                                  else "after" if lost > t else "same_sample"),
            mode=("both" if dx < -1.e-9 and dy > 1.e-9 else "runner_advanced" if dy > 1.e-9
                  else "leader_retreated" if dx < -1.e-9 else "negligible"),
            rule=("both" if low[lost] and narrow[lost] else "gap" if narrow[lost] else "gain"),
            leader_change_um=dx, runner_change_um=dy, margin_um=margin[lost],
        )
    return out, lost


def analyze(stage, case, groups):
    with np.load(model.path((stage, case, 10000, 60, groups)), allow_pickle=False) as z:
        if "groups" in z:
            np.testing.assert_array_equal(z["groups"], groups)
        tips, soma = z["tips"], z["soma"]
        n = len(groups) * 8
        if tips.shape != (MISSING, n, 6, 2) or soma.shape != (n, 2):
            raise ValueError(f"Unexpected trajectory dimensions for {stage} {case}")
        primary = np.linalg.norm(tips, axis=-1) <= 2.
        daughter = np.zeros_like(primary)
        if "length" in z:
            d = z["length"]
            _, child = endpoints(tips - soma[:, None], d, z["angle"])
            daughter = (d > 0.) & (np.linalg.norm(soma[:, None] + child, axis=-1) <= 2.)
    hit = primary | daughter
    now = hit.any(-1)
    reached = np.maximum.accumulate(now, axis=0)
    length = np.linalg.norm(tips - soma[:, None], axis=-1)
    gain = length - length[0]
    second = np.partition(gain, -2, axis=-1)[:, :, [-2]]
    lead = (gain >= 5. - TOL) & (gain - second >= 2. - TOL)
    count = lead.cumsum(0, dtype=np.int32)
    count[25:] = count[25:] - count[:-25]
    qualified = count == 25
    leader = score(tips, soma)["leader"]
    np.testing.assert_array_equal(qualified[TEN], leader[:, None] == np.arange(6))
    rolling = qualified.any(-1)
    ever = np.maximum.accumulate(rolling, axis=0)
    held = np.zeros_like(rolling)
    held[TEN:] = np.logical_and.accumulate(qualified[TEN:], axis=0).any(-1)
    series = dict(
        current_leader=rolling, ever_leader=ever,
        ever_before_first_contact=np.maximum.accumulate(rolling & ~reached, axis=0),
        ever_contact=reached, in_contact=now,
        ever_leader_without_8_10_lead=ever & ~rolling[TEN] & (np.arange(MISSING)[:, None] >= TEN),
        held_from_8=held, multiple_families_in_contact=hit.sum(-1) >= 2,
        ever_multiple_families=np.maximum.accumulate(hit, axis=0).sum(-1) >= 2,
    )
    dwell, breaks, events = [], [], {}
    for j, a in enumerate(leader):
        t = first(now[:, j])
        key = groups[j // 8], j % 8 + 1
        record = dict(case=case, cohort=stage, group=key[0], cell=key[1],
                      leader_arm_8_10=int(a + 1) if a >= 0 else "",
                      first_lead_end_min=minutes(first(rolling[:, j])), first_contact_min=minutes(t),
                      held30=int(held[360, j]), held60=int(held[END, j]))
        info = dwell_stats(hit[:, j], primary[:, j], daughter[:, j], t)
        dwell.append({**record, **info})
        if a >= 0:
            details, lost = break_stats(gain[:, j], a, t, hit[min(t, END), j])
            np.testing.assert_array_equal(held[TEN:, j], np.arange(TEN, MISSING) < lost)
            breaks.append({**record, "first_families": info["first_families"], **details})
            events[key] = (int(a + 1), t, lost, details)
    return {k: v.sum(1) for k, v in series.items()}, dwell, breaks, events


def aligned(events, cases):
    """Compare the same cells at the same elapsed time since each model's arrival."""
    common = set.intersection(*(set(events[c]) for c in cases))
    same = sorted(k for k in common if len({events[c][k][0] for c in cases}) == 1)
    rows, curves = [], []
    for h in WINDOWS:
        keep = [k for k in same if all(TEN <= events[c][k][1] <= END - RATE * h
                                     and events[c][k][1] < events[c][k][2] for c in cases)]
        steps = np.arange(h * RATE + 1)
        counts = {}
        for c in cases:
            delta = np.array([events[c][k][2] - events[c][k][1] for k in keep])
            counts[c] = (delta[:, None] > steps).sum(0)
            assert counts[c][0] == len(keep)
            if keep:
                changes = [np.mean([events[c][k][3][f"{name}_{h}_um"] for k in keep])
                           for name in ("leader_growth", "competitor_growth", "margin_change")]
                np.testing.assert_allclose(changes[0] - changes[1], changes[2], atol=1.e-10)
                print(f"At +{h} min {c}, retained {counts[c][-1]}/{len(keep)}, "
                      f"mean leader, strongest competitor and margin changes in um",
                      *(round(float(x), 4) for x in changes))
        for i in steps:
            curves.append(dict(followup_min=h, min=i / RATE, cells=len(keep),
                               **{c: counts[c][i] for c in cases}))
        for k in keep:
            rows.append(dict(followup_min=h, group=k[0], cell=k[1], primary_arm=events[cases[0]][k][0],
                             **{c: events[c][k][3][f"lead_through_{h}_after_contact"] for c in cases}))
    return rows, curves


def dwell_comparisons(rows):
    """New minus each reference. Resample entire paired groups of eight cells.

    The denominator here is the full simulation, including zero dwell when
    no contact occurred. The printed arrival-only means condition on arrival.
    """
    grouped = {c: {(r["group"], r["cell"]): r for r in rows if r["case"] == c} for c in CASES}
    ids = sorted(grouped["contact"])
    metrics = ("ever_multiple_families", "ever_simultaneous_families", "dwell_min",
               "simultaneous_dwell_min")
    effects = []
    for ref in ("both", "original_on"):
        assert ids == sorted(grouped[ref])
        for key in metrics:
            x, y = (np.array([grouped[c][k][key] for k in ids]) for c in ("contact", ref))
            delta = (x - y).reshape(-1, 8).mean(1)
            lo, hi = interval(delta)
            effects.append(dict(reference=ref, metric=key, cells=len(ids), contact_mean=x.mean(),
                                ref_mean=y.mean(), difference=delta.mean(), lower=lo, upper=hi))
    return effects


def main():
    if set(model.FIRST) & set(model.FRESH):
        raise ValueError("Overlapping primary and replication preparations")
    times, dwell, breaks, events = [], [], [], {}
    for case in CASES:
        parts = [analyze(stage, case, groups) for stage, groups in COHORTS]
        d = [row for part in parts for row in part[1]]
        b = [row for part in parts for row in part[2]]
        events[case] = {k: v for part in parts for k, v in part[3].items()}
        series = {k: sum(part[0][k] for part in parts) for k in parts[0][0]}
        assert len(b) == len(events[case]) == series["held_from_8"][TEN]
        assert sum(row["ever_multiple_families"] for row in d) == series["ever_multiple_families"][-1]
        for t in range(MISSING):
            times.append(dict(case=case, min=t / RATE, cells=len(d),
                              **{k: v[t] for k, v in series.items()}))
        dwell.extend(d)
        breaks.extend(b)
        arrived = [r for r in d if r["first_contact_min"] != ""]
        print(case, len(d), "cells,", len(arrived), "arrived,", len(b), "early leaders,",
              sum(r["leader_family_arrived_first"] == 1 for r in b), "leader family arrived first")
        for field in ("first_break_relative", "rule", "mode"):
            print(field, dict(Counter(r[field] for r in b)))
        for is_first in (True, False):
            subset = [r for r in b if r["leader_family_arrived_first"] == is_first]
            print("Leader family arrived first", is_first, "total, held to 30 and 60",
                  len(subset), sum(r["held30"] for r in subset), sum(r["held60"] for r in subset))
        for field in ("ever_multiple_families", "ever_simultaneous_families", "ever_simultaneous_tips",
                      "ever_daughter_contact", "departed_first_family", "first_family_at60", "at60"):
            print(field, sum(r[field] for r in arrived))
        print("Cells departing", sum(r["departures"] > 0 for r in arrived))
        if arrived:
            for field in ("dwell_min", "first_episode_min", "first_family_dwell_min",
                          "other_family_dwell_min", "simultaneous_dwell_min"):
                print("Mean among arrivals", field, round(np.mean([r[field] for r in arrived]), 4))
    matched, curves = aligned(events, CASES)
    write("time", times)
    write("dwell", dwell)
    write("dwell_comparisons", dwell_comparisons(dwell))
    write("breaks", breaks)
    write("aligned", matched)
    write("aligned_time", curves)


if __name__ == "__main__":
    main()

"""Score local stabilization and long-range inhibition archives and compare matched preparations after movement.

Run with --partial to analyze completed archives while jobs are still running.
Cell counts become fractions in paired.csv. Joint contact is per preparation.
Intervals use the paired preparation bootstrap from membrane_compare_analysis.
"""
import argparse
import csv
from io import BytesIO
import json

import numpy as np

import stability as model
from emergence_metrics import score, TOL
from membrane_compare_analysis import interval
from ramified_score import evaluate, COUNTS, CELL_COUNTS


BASELINES = ("original_on", "coupled")
PERSISTENCE = ("held30", "held60")
CELL_COUNTS = (*CELL_COUNTS, *PERSISTENCE)
COUNTS = (*COUNTS, *PERSISTENCE)
PAIR_METRICS = (*CELL_COUNTS, "joint60", "rmst60", "births", "pruned", "tips60",
                "early", "v2024_arrival")
OUTCOMES = ("neither", "reference_only", "test_only", "same", "different")
HEADER = ("cohort", "case", "dose", "radius")
PAIR_HEADER = ("cohort", "case", "dose", "reference")


def write(name, rows, fields):
    # Audit records may have different diagnostics across enabled resources.
    columns = dict.fromkeys(fields)
    for row in rows:
        columns.update(dict.fromkeys(row))
    with (model.OUT/(name+".csv")).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def previous():
    with (model.OUT.parent/"transport"/"summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        return {(r["cohort"], r["case"], int(r["dose"]), int(r["radius"])): r
                for r in csv.DictReader(stream) if r["case"] in BASELINES}


def persistence(tips, soma, leaders):
    """Count cells retaining their original arm at every 5 s frame from minute 8.

    Gains always use the initial shaft lengths. The continuous criterion includes
    both endpoints. Its denominator is the full eight-cell preparation.
    """
    n = len(leaders)
    if n % 8 or tips.shape != (721, n, 6, 2) or soma.shape != (n, 2):
        raise ValueError("Unexpected trajectory dimensions")
    length = np.linalg.norm(tips-soma[:, None], axis=-1)
    gain = length[96:]-length[0]
    runner = np.partition(gain, -2, axis=-1)[..., [-2]]
    ok = (gain >= 5.-TOL) & (gain-runner >= 2.-TOL)
    initial = ok[:25].all(0)
    np.testing.assert_array_equal(initial, leaders[:, None] == np.arange(6))
    # Keep arm identity until after testing every frame, including t=8.
    return {f"held{end}": ok[:12*end-96+1].all(0).any(1).reshape(-1, 8).sum(1)
            for end in (30, 60)}


def collect(partial):
    old = previous()
    summaries, preps, audits = [], [], []
    starts, runs = {}, {}
    for job in model.design():
        stage, case, dose, radius, groups = job
        groups = tuple(groups)
        h = dict(zip(HEADER, job[:4]))
        key = stage, case, dose
        if key in runs:
            raise ValueError(f"Repeated condition {key}")
        path = model.path(job)
        if partial and not path.is_file():
            print("Pending", path.name, flush=True)
            continue
        with np.load(BytesIO(path.read_bytes()), allow_pickle=False) as a:
            if "groups" in a:
                np.testing.assert_array_equal(a["groups"], groups)
            d = {k:a[k] for k in ("soma", "tips", "expr", "caps", "angle", "length") if k in a}
            if case in BASELINES:
                saved = old[stage, case, dose, radius]
                diag = {k:saved[k] for k in ("ca_sd", "top_share")}
            else:
                diag = {k:float(a[k].item()) for k in ("ca_sd", "top_share")}
                audit = json.loads(a["audit"].item())
                if any(k in audit and audit[k] != val for k, val in h.items()):
                    raise ValueError(f"Wrong audit metadata in {path}")
                audits.append({**h, **audit})
        if case != "original_on":
            ca, share = float(diag["ca_sd"]), float(diag["top_share"])
            if not (np.isfinite(ca) and ca >= 0. and 0. <= share <= 1.):
                raise ValueError(f"Invalid calcium or release diagnostic in {path}")
            if not {"angle", "length"} <= d.keys():
                raise ValueError(f"Missing daughter geometry in {path}")
        layout = (d["tips"][0].copy(), d["soma"], d["expr"], d["caps"])
        for x, y in zip(layout, starts.setdefault((groups, radius), layout)):
            np.testing.assert_array_equal(x, y)
        m = evaluate(d, groups)
        leaders = score(d["tips"], d["soma"])["leader"].copy()
        np.testing.assert_array_equal((leaders.reshape(-1, 8) >= 0).sum(1), m["leaders"])
        m.update(persistence(d["tips"], d["soma"], leaders))
        runs[key] = groups, m, leaders
        totals = {k:int(x.sum()) if k in (*COUNTS, "n2024_arrival") else
                  (np.nanmean(x) if np.isfinite(x).any() else np.nan) for k, x in m.items()}
        if case in BASELINES:
            # Verify all archived counts and means against the previous report.
            for metric, value in totals.items():
                if metric in PERSISTENCE and metric not in saved:
                    continue
                np.testing.assert_allclose(value, float(saved[metric]), rtol=0., atol=1.e-10,
                                           equal_nan=True, err_msg=f"{path.name} {metric}")
        summaries.append(dict(**h, n_preps=len(groups), n_cells=len(leaders), **totals, **diag))
        preps.extend(dict(**h, group=g, **{k:x[i] for k, x in m.items()})
                     for i, g in enumerate(groups))
        print(stage, case, dose, *(totals[k] for k in ("leaders", "held30", "held60", "hit30", "hit60", "joint60", "lost")),
              round(totals["rmst60"], 4), round(totals["v2024_arrival"], 4), flush=True)
    return summaries, preps, audits, runs


def contrasts(cases):
    """Both mechanisms versus all others, then every model versus each benchmark."""
    if "both" in cases:
        for ref in cases:
            if ref != "both":
                yield "both", ref
    for ref in BASELINES:
        if ref in cases:
            for case in cases:
                if case not in ("both", ref):
                    yield case, ref


def paired(runs):
    effects, comparisons = [], []
    panels = [(s, (s,), dose) for s, dose in dict.fromkeys((s, d) for s, _, d in runs)]
    panels.extend([("pooled", ("primary", "replication"), 10000),
                   ("matched_pooled", ("paired", "freshpairs"), 10000)])
    for stage, parts, dose in panels:
        cases = [c for s, c, d in runs if s == parts[0] and d == dose
                 and all((p, c, dose) in runs for p in parts)]
        for case, ref in contrasts(cases):
            h = dict(cohort=stage, case=case, dose=dose, reference=ref)
            tests = [runs[s, case, dose] for s in parts]
            refs = [runs[s, ref, dose] for s in parts]
            groups = tuple(g for batch, _, _ in tests for g in batch)
            if (len(set(groups)) != len(groups) or
                    groups != tuple(g for batch, _, _ in refs for g in batch)):
                raise ValueError(f"Unmatched or repeated preparation in {h}")
            for key in PAIR_METRICS:
                delta = np.concatenate([a[1][key].astype(float)-b[1][key] for a, b in zip(tests, refs)])
                if key in CELL_COUNTS:
                    delta = delta/8.
                if not np.isfinite(delta).all():
                    continue
                lo, hi = interval(delta)
                effects.append(dict(**h, metric=key, difference=delta.mean(), lower=lo, upper=hi))
            a = np.concatenate([r[2] for r in tests])
            b = np.concatenate([r[2] for r in refs])
            outcomes = np.select([(a<0)&(b<0), a<0, b<0, a==b], OUTCOMES[:4], OUTCOMES[4])
            print(stage, dose, case, "vs", ref, *(f"{k}={int((outcomes == k).sum())}"
                                                 for k in OUTCOMES), flush=True)
            if len(parts) > 1:
                continue  # Each constituent cell already has a row.
            for k, result in enumerate(outcomes):
                comparisons.append(dict(**h, group=groups[k//8], cell=k%8+1,
                                        test_leader=a[k]+1 if a[k]>=0 else "",
                                        reference_leader=b[k]+1 if b[k]>=0 else "", outcome=result))
    return effects, comparisons


def main(partial=False):
    summaries, preps, audits, runs = collect(partial)
    if not runs:
        print("No completed runs yet")
        return
    effects, comparisons = paired(runs)
    model.OUT.mkdir(parents=True, exist_ok=True)
    write("summary", summaries, HEADER)
    write("preparations", preps, HEADER)
    write("audit", audits, HEADER)
    write("paired", effects, (*PAIR_HEADER, "metric", "difference", "lower", "upper"))
    write("leaders", comparisons, (*PAIR_HEADER, "group", "cell", "test_leader", "reference_leader", "outcome"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    main(parser.parse_args().partial)

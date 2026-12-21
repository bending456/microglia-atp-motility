"""Rescore uninterrupted process leadership and paired component contrasts.

Run python -B robustness.py with the supplied minima.csv and NumPy. Specify
--output DIR for a fresh output directory. To derive minima.csv again from a
full local trajectory archive use --archives PATH_TO_MODEL_RESULTS.

Each positive-margin definition admits at most one qualifying arm at minute
8. For that candidate we retain the minimum gain from baseline and minimum
advantage over any other arm, separately, across every 5 s sample including
both endpoints. This suffices to rescore arbitrary positive margins at the
three endpoints without redistributing full trajectories. In a tie at minute
8 either candidate fails every positive margin used here.

All stratified samplers refer to the same 24 groups of eight cells. Never
combine them as independent observations. In the matched sampler "both"
denotes the parent model, "anchor" adds only local withdrawal resistance,
"broadcast" adds only increased outgoing inhibition, and "contact" adds both
effects. Interaction = contact - anchor - broadcast + both on the risk scale.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIRST = tuple(range(245, 253))
NEXT = tuple(range(601, 617))
GROUPS = FIRST + NEXT
CASES = {"standard": ("original_on", "both", "contact"),
         "matched": ("both", "anchor", "broadcast", "contact")}
DIRS = {"original_on": "armca", "both": "stability"}
GAINS, MARGINS, ENDS = (3, 5, 7), (1, 2, 3, 5), (10, 30, 60)
TOL = 1.e-8
N = 8 * len(GROUPS)
DRAWS, SEED = 20_000, 20261221


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def extract(archive, dest, *, family=False):
    records, starts = [], {}
    for sampler, stages in (("standard", ("primary", "replication")),
                            ("matched", ("paired", "freshpairs"))):
        for stage, groups in zip(stages, (FIRST, NEXT)):
            for case in CASES[sampler]:
                name = f"{stage}_{case}_10000_60_{groups[0]}.npz"
                file = archive / DIRS.get(case, "contact") / "runs" / name
                with np.load(file, allow_pickle=False) as data:
                    meta = json.loads(data["meta"].item())
                    want = dict(case=case, cohort=stage, dose=10000, radius=60,
                                groups=list(groups), quantiles=(sampler=="matched"))
                    require(all(meta[k]==v for k, v in want.items()), str(file))
                    np.testing.assert_array_equal(data["groups"], groups)
                    tips, soma = data["tips"], data["soma"]
                    child = data["length"] if family and case!="original_on" else None
                    baseline = (tips[0].copy(), soma, data["expr"], data["caps"])
                for p, q in zip(baseline, starts.setdefault(groups, baseline)):
                    np.testing.assert_array_equal(p, q)
                n = 8 * len(groups)
                require(tips.shape == (721, n, 6, 2), "Unexpected dimensions")
                length = np.linalg.norm(tips - soma[:, None], axis=-1)
                if child is not None:
                    require(child.shape==length.shape and (child>=0).all() and
                            not child[0].any(), "Invalid daughter lengths")
                    length += child
                gain = length[96:] - length[0]
                require(np.isfinite(gain).all(), "Non-finite input")
                index = np.arange(n)
                arm = gain[0].argmax(axis=1)
                own = gain[:, index, arm]
                rival = np.where(np.arange(6)==arm[:, None], -np.inf, gain).max(axis=2)
                advantage = own - rival
                # Cross-check with the two largest gains at each frame and
                # an explicit test against leader changes within the window.
                rank = np.sort(gain, axis=2)
                top = rank[:, :, -1]
                gap = top - rank[:, :, -2]
                same = (gain.argmax(axis=2)==arm)
                minima = {}
                for end in ENDS:
                    window = slice(None, (end-8)*12 + 1)
                    lo = own[window].min(axis=0)
                    sep = advantage[window].min(axis=0)
                    minima[f"min_gain_{end}_um"] = lo
                    minima[f"min_margin_{end}_um"] = sep
                    for g in GAINS:
                        for m in MARGINS:
                            direct = (same[window] & (top[window] >= g-TOL)
                                      & (gap[window] >= m-TOL)).all(axis=0)
                            np.testing.assert_array_equal(direct, (lo>=g-TOL)&(sep>=m-TOL))
                for i in index:
                    records.append(dict(sampler=sampler, case=case, group=groups[i//8],
                                        cell=i%8 + 1, candidate_at_8=arm[i]+1,
                                        **{k:float(v[i]) for k, v in minima.items()}))
    save(dest, records)
    print(f"Derived {len(records)} cell-model records from 14 trajectory files.")


def load(path):
    records = read(path)
    index = {(r["sampler"], r["case"], int(r["group"]), int(r["cell"])):r for r in records}
    require(len(index)==len(records)==N*7, "Repeated or missing cells")
    arrays = {}
    for sampler, cases in CASES.items():
        for case in cases:
            rows = [index[sampler,case,group,cell] for group in GROUPS for cell in range(1,9)]
            pair = np.array([[[float(r[f"min_{measure}_{end}_um"]) for r in rows]
                              for measure in ("gain", "margin")] for end in ENDS])
            require(np.isfinite(pair).all() and (np.diff(pair,axis=0)<=0.).all(),
                    "Minima must be finite and nonincreasing")
            arrays[sampler,case] = pair
    return arrays


def indicators(arrays, sampler, g, m, end):
    result = {}
    for case in CASES[sampler]:
        gain, margin = arrays[sampler,case][ENDS.index(end)]
        result[case] = ((gain>=g-TOL)&(margin>=m-TOL)).astype(int)
    return result


def bootstrap():
    k = len(GROUPS)
    return np.random.default_rng(SEED).multinomial(k, np.full(k,1/k), size=DRAWS)


def contrast(v, draws):
    totals = v.reshape(len(GROUPS), 8).sum(axis=1)
    # Paired resampling of complete preparations. Use inverse empirical CDF
    # percentiles, without interpolation, for these discrete outcomes.
    values = np.sort(draws @ totals)
    counts = np.array([totals.sum(), values[DRAWS//40-1], values[DRAWS*39//40-1]])
    return tuple(int(x) for x in counts), tuple(round(v, 8) for v in 100*counts/N)


def main(path, out):
    data = load(path)
    draws = bootstrap()
    require((draws.sum(axis=1)==len(GROUPS)).all(), "Bootstrap sample size changed")
    table = []
    for g in GAINS:
        for m in MARGINS:
            for end in ENDS:
                y = indicators(data, "standard", g, m, end)
                _, (d, lo, hi) = contrast(y["contact"]-y["both"], draws)
                _, (b, left, right) = contrast(y["contact"]-y["original_on"], draws)
                table.append(dict(gain_um=g, margin_um=m, end_min=end, n=N,
                                  **{k:int(v.sum()) for k,v in y.items()},
                                  delta_pp=d, lo_pp=lo, hi_pp=hi, vs_priority_pp=b,
                                  vs_priority_lo_pp=left, vs_priority_hi_pp=right))
    save(out/"threshold_sensitivity.csv", table)
    print(f"Paired percentile bootstrap, {DRAWS} draws, seed {SEED}, 24 groups of 8.")
    for r in table:
        if r["end_min"]==60 or (r["gain_um"],r["margin_um"])==(5,2):
            print("Thresholds and end",r["gain_um"],r["margin_um"],r["end_min"],
                  "| original, previous, contact",r["original_on"],r["both"],r["contact"],
                  "| change from previous (pp)",r["delta_pp"],r["lo_pp"],r["hi_pp"])
    y = indicators(data,"matched",5,2,60)
    b,a,i,j = (y[c] for c in CASES["matched"])
    print("Matched uninterrupted leaders to 60 min", {k:int(v.sum()) for k,v in y.items()})
    effects = []
    for name, v in (("anchor_vs_both",a-b), ("broadcast_vs_both",i-b),
                    ("contact_vs_both",j-b), ("contact_vs_broadcast",j-i),
                    ("contact_vs_anchor",j-a), ("interaction",j-a-i+b)):
        (n, l, h), (d, lo, hi) = contrast(v, draws)
        pair = name!="interaction"
        effects.append(dict(contrast=name, n=N, count_difference=n, count_low=l, count_high=h,
                            delta_pp=d,lo_pp=lo,hi_pp=hi,
                            gained=int((v>0).sum()) if pair else "",
                            lost=int((v<0).sum()) if pair else ""))
        print(name,"| count",n,l,h,"| pp",d,lo,hi)
    save(out/"factorial.csv", effects)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives",type=Path,help="Full model/results archive, optional.")
    p.add_argument("--output",type=Path,default=HERE,help="Output directory.")
    args = p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.archives:
        minima = args.output / "minima.csv"
        extract(args.archives, minima)
    else:
        minima = HERE / "minima.csv"
    main(minima, args.output)

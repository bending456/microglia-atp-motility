"""Check uninterrupted leadership after including the live daughter of each primary.

Use python -B family.py next to robustness.py and family_minima.csv.
With --archives PATH_TO_MODEL_RESULTS, reconstruct the compact input from
the same 14 local archives used by robustness.py. Length for each primary
family at one frame is shaft length plus its attached daughter's current
length, zero if absent. Gain is measured against the family's own baseline.
The candidate family is chosen anew by gain at minute 8. These counts do
not condition on meeting the primary-only criterion.
"""
import argparse
from pathlib import Path
import robustness as rb


def main(path, dest):
    data = rb.load(path)
    draws = rb.bootstrap()
    rows = []
    for sampler, cases in rb.CASES.items():
        for end in rb.ENDS:
            scores = rb.indicators(data, sampler, 5, 2, end)
            prior = scores["both"]
            for case in cases:
                if case=="both":
                    continue
                arm = scores[case]
                delta = arm - prior
                (net, low, high), (pp, lo_pp, hi_pp) = rb.contrast(delta, draws)
                row = dict(sampler=sampler,end_min=end,case=case,reference="both",
                           n=rb.N,case_count=int(arm.sum()),reference_count=int(prior.sum()),
                           gained=int((delta>0).sum()),lost=int((delta<0).sum()),
                           count_difference=net,count_low=low,count_high=high,
                           delta_pp=pp,lo_pp=lo_pp,hi_pp=hi_pp)
                rows.append(row)
                print(sampler, end, "min", case, row["case_count"], "vs both",
                      row["reference_count"], "| change (pp)", pp, lo_pp, hi_pp)
    rb.save(dest/"family.csv", rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archives",type=Path,help="Full model/results archive, optional.")
    cli.add_argument("--output",type=Path,default=rb.HERE,help="Output directory.")
    args = cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    minima = (args.output if args.archives else rb.HERE)/"family_minima.csv"
    if args.archives:
        rb.extract(args.archives, minima, family=True)
    main(minima, args.output)

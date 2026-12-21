"""Replicate the matched component comparison on 128 further cells.

These two additional runs were chosen after viewing the first 64 cells.
Run after contact_run.py. Keep the main run plan and source hashes fixed.
"""
import json
import csv
import numpy as np
from contact_run import run, provenance
from contact import OUT, path, FIRST, FRESH
from contact_analysis import retention, score, evaluate, interval

CASES = ("both","anchor","broadcast","contact")
STAGES = (("paired",FIRST),("freshpairs",FRESH))


def compare():
    results = []
    effects = []
    for cohort, groups in STAGES:
        h = {}
        initial = None
        for case in CASES:
            job = (cohort, case, 10000, 60, groups)
            if cohort=="freshpairs" and case in ("anchor","broadcast"):
                run(job)
            with np.load(path(job), allow_pickle=False) as src:
                meta = json.loads(src["meta"].item())
                assert all(meta[k]==v for k,v in provenance(job).items())
                row = {k:src[k] for k in ("tips","soma","expr","caps","length","angle")}
                if case!="both":
                    audit = json.loads(src["audit"].item())
                    assert max(audit[k] for k in ("budget_error","feedback_error")) < 1.e-8
            start = (row["tips"][0],row["soma"],row["expr"],row["caps"])
            if initial is None:
                initial = start
            for x,y in zip(initial, start, strict=True):
                np.testing.assert_array_equal(x,y)
            leader = score(row["tips"], row["soma"])["leader"]
            held = retention(row["tips"], row["soma"], leader)
            h[case] = {"leaders":leader>=0, **held}
            m = evaluate(row, groups)
            results.append(dict(cohort=cohort, case=case, n=8*len(groups),
                                **{k:int(v.sum()) for k,v in h[case].items()},
                                hit60=int(m["hit60"].sum()), lost=int(m["lost"].sum()),
                                rmst60=float(m["rmst60"].mean())))
            print(results[-1],flush=True)
        for case,ref in (("contact","anchor"),("contact","broadcast"),
                         ("anchor","both"),("broadcast","both")):
            for metric in ("leaders","held30","held60"):
                a,b = h[case][metric], h[ref][metric]
                delta = (a.astype(float)-b).reshape(-1,8).mean(1)
                low,high = interval(delta)
                effects.append(dict(cohort=cohort,case=case,reference=ref,metric=metric,
                    difference=float(delta.mean()),lower=low,upper=high,
                    gained=int((a&~b).sum()),lost=int((~a&b).sum())))
                if metric=="held60":
                    print(effects[-1],flush=True)
    for name,rows in (("ablation",results),("ablation_differences",effects)):
        with (OUT/(name+".csv")).open("w",newline="",encoding="utf8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__=="__main__":
    compare()

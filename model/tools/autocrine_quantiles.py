"""Sensitivity to stochastic coupling. Fix the receptor-sampling quantile
per patch and step so a changed ligand cannot shift the entire RNG stream.
This changes the random realization for both treatments, preserving the
binomial conditional law and all calibrated motor rules.
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from scipy.stats import binom
import autocrine as au
from ramified_score import evaluate

def quantile(self,n,p):
    u=np.concatenate([g.random(a.shape) for g,a in
                    zip(self.gens,p.reshape(-1,8,*p.shape[1:]),strict=True)])
    q=binom.ppf(np.maximum(np.finfo(float).tiny,u),n,p)
    assert np.isfinite(q).all() and q.min()>=0 and q.max()<=n
    return q.astype(int)

def one(job):
    stage,case,dose,radius,groups=job
    with patch.object(au.p.BlockRandom,"binomial",quantile):
        data=au.simulate(case,dose,radius,groups)
    assert float(data["mass_error"])<1.e-8
    m=evaluate(data,groups)
    print(stage,case,m["leaders"].sum(),m["hit30"].sum(),m["hit60"].sum(),
          m["lost"].sum(),m["rmst60"].mean(),flush=True)
    return [dict(stage=stage,case=case,dose=dose,group=g,**{k:v[i] for k,v in m.items()})
            for i,g in enumerate(groups)]

if __name__=="__main__":
    jobs=[j for j in au.design() if j[0] in ("primary","replication","dose") and j[1] in ("branch","mixed")]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[r for batch in pool.map(one,jobs) for r in batch]
    with (au.OUT/"matched_quantiles.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

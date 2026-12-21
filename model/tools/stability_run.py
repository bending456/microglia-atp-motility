"""Audit feedback from stored signals, check inherited rules and archive results."""
import time
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import numpy as np
import stability as c
import transport_run as base
from stability_analysis import persistence, score, evaluate


def provenance(job):
    stage,case,dose,radius,groups=job
    mode=case if case in c.BASELINES else ("silent" if case=="silent" else "coupled")
    meta=base.provenance((stage,mode,dose,radius,groups))
    if case not in c.BASELINES:
        name="tools/stability.py"
        meta["sources"][name]=sha256((base.ROOT/name).read_bytes()).hexdigest()
    meta["case"]=case
    return meta


def verify(z,job):
    stage,case,dose,radius,groups=job
    mode="silent" if case=="silent" else "coupled"
    report=base.verify(z,(stage,mode,dose,radius,groups))
    L,G,tau=c.CASES[case]
    prior=np.concatenate([np.full_like(z["actin"][:1,:,:6],.125),z["actin"][:-1,:,:6]])
    drive=prior**2/(prior**2+.04)*z["stimulus"][:,:,:6]
    zeta=np.zeros_like(drive)
    loss=np.exp(-5./tau)
    for i in range(len(zeta)):
        zeta[i]=(zeta[i-1]*loss if i else 0.)+(1.-loss)*drive[i]
    cross=(zeta**2)@(1.-np.eye(6))
    if case=="global":
        cross=np.broadcast_to(cross.mean(2,keepdims=True),cross.shape)
    r=1./(1.+L*zeta**2)
    f=1./(1.+G*cross*(1. if case=="no_shield" else r))
    delta=z["input_delta"]
    adjusted=np.maximum(delta,0.)*f+np.minimum(delta,0.)*r
    errors=[]
    for key,ref in (("memory",zeta),("inhibitor",cross),("extend_factor",f),("retract_factor",r),
                    ("regulated_delta",adjusted),("original",np.maximum(adjusted,0.))):
        errors.append(np.abs(z[key][:,:,:6]-ref).max())
    if not np.isfinite(errors).all() or max(errors)>1.e-9:
        raise ArithmeticError("Feedback replay failed "+str(errors))
    report["feedback_error"]=float(max(errors))
    for key,change in (("input",delta),("adjusted",adjusted)):
        report[key+"_extension10"]=float(np.maximum(change[:120],0.).sum((0,2)).mean())
        report[key+"_withdrawal10"]=float(np.maximum(-change[:120],0.).sum((0,2)).mean())
    return report


def run(job):
    stage,case,dose,radius,groups=job
    dst=c.path(job)
    meta=provenance(job)
    if dst.exists():
        with np.load(dst) as z:
            old=json.loads(z["meta"].item())
            if any(old[k]!=val for k,val in meta.items()):
                raise ValueError("Changed inputs "+dst.name)
        print("Verified stored inputs",dst.name,flush=True)
        return
    if case in c.BASELINES:
        raise FileNotFoundError(str(dst))
    stamp=time.monotonic()
    z=c.simulate(case,dose,radius,groups,quantiles=stage in c.PAIRED)
    m=evaluate(z,groups)
    m.update(persistence(z["tips"],z["soma"],score(z["tips"],z["soma"])["leader"]))
    print(dst.stem,*(int(m[k].sum()) for k in ("leaders","held30","held60","hit30","hit60","lost")),
          round(m["rmst60"].mean(),4),flush=True)
    try:
        checked=verify(z,job)
    except Exception as exc:
        print("Audit failure",dst.stem,str(exc),flush=True)
        raise
    head=dict(cohort=stage,case=case,dose=dose,radius=radius)
    if meta!=provenance(job):
        raise ValueError("Source changed")
    q=z["flux"][:120,:,1:7]
    total=q.sum(2)
    ok=total>0.
    top=float((q.max(2)[ok]/total[ok]).mean()) if ok.any() else 0.
    sd=z["local_ca"][:120,:,:6].std(2).mean()
    tmp=dst.with_suffix(".partial")
    keys=("soma","tips","enabled","expr","caps","length","angle","pool")
    extras={k:z[k][:120] for k in ("actin","motors","polymer_free","motor_free","request",
                                  "approved","ready","internal","inserted","recycled","mobilized","stimulus","need","original","engaged","supply_factor","memory","inhibitor","extend_factor","retract_factor","input_delta","regulated_delta")}
    with tmp.open("wb") as fp:
        np.savez_compressed(fp,meta=json.dumps(meta,sort_keys=True),groups=np.array(groups),
                            audit=json.dumps(dict(**head,**checked)),ca_sd=sd,top_share=top,
                            **{k:z[k] for k in keys},**extras)
    tmp.replace(dst)
    print("Audited",dst.name,round(time.monotonic()-stamp,1),"s",flush=True)


if __name__=="__main__":
    (c.OUT/"runs").mkdir(parents=True,exist_ok=True)
    jobs=list(c.design())
    new=[j for j in jobs if j[1] not in c.BASELINES]
    new.sort(key=lambda j: (0 if j[1]=="both" and j[0] in ("primary","replication") else
                            1 if j[0]=="primary" else 2 if j[0] in ("paired","freshpairs") and j[1]=="both" else 3))
    with ProcessPoolExecutor(max_workers=3) as batch:
        fut=[batch.submit(run,j) for j in new]
        for j in jobs:
            if j not in new:
                run(j)
        for task in as_completed(fut):
            task.result()
    print("Finished",len(jobs),"conditions",flush=True)

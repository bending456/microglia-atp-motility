"""Run the contact patch experiments and replay the controls against saved positions."""
import time
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import numpy as np
import contact as c
import stability_run
import transport_run as base
from ramified_geometry import endpoints
from stability_analysis import persistence, score, evaluate


def provenance(job):
    stage,case,dose,radius,groups=job
    if case in c.BASELINES:
        return stability_run.provenance(job)
    mode="both" if dose else "silent"
    meta=stability_run.provenance((stage,mode,dose,radius,groups))
    meta["case"]=case
    name="tools/contact.py"
    meta["sources"][name]=sha256((base.ROOT/name).read_bytes()).hexdigest()
    return meta


def verify(z,job):
    stage,case,dose,radius,groups=job
    spec=c.CASES[case]
    mode="silent" if dose==0 else "coupled"
    report=base.verify(z,(stage,mode,dose,radius,groups))
    L,G,tau=c.old.CASES["both"]
    xy=z["tips"][:-1]
    d=z["length"][:-1]
    soma=z["soma"][:,None]
    _,branch=endpoints(xy-soma,d,z["angle"][:-1])
    expected=np.linalg.norm(xy,axis=-1)<=spec.radius
    if spec.daughters:
        expected |= (d>0.) & (np.linalg.norm(branch+soma,axis=-1)<=spec.radius)
    if not dose:
        expected[:]=False
    np.testing.assert_array_equal(expected,z["touched"])
    h=np.zeros_like(d)
    for i,cond in enumerate(expected):
        prev=h[i-1] if i else 0.
        h[i]=np.where(cond,1.-(1.-prev)*np.exp(-5./spec.on),prev*np.exp(-5./spec.off))
    report.update(touched_cells=int(expected.any((0,2)).sum()),peak_trace=float(h.max()),
                  mean_contact_min=float(expected.any(2).sum(0).mean()/12.),
                  mean_trace60=float(h[-1].max(1).mean()))
    if h.min()<0 or h.max()>1. or not np.isfinite(h).all():
        raise ArithmeticError("Invalid trace")
    prior=np.concatenate([np.full_like(z["actin"][:1,:,:6],.125),z["actin"][:-1,:,:6]])
    drive=prior**2/(prior**2+.04)*z["stimulus"][:,:,:6]
    zeta=np.zeros_like(drive)
    loss=np.exp(-5./tau)
    for i in range(len(zeta)):
        zeta[i]=(zeta[i-1]*loss if i else 0.)+(1.-loss)*drive[i]
    cross=(zeta**2)@(1.-np.eye(6))
    competing=(h*h)@(1.-np.eye(6))
    r=1./((1.+L*zeta**2)*(1.+spec.local*h*h))
    f=1./(1.+(G*cross+spec.remote*competing)/(1.+L*zeta**2))
    delta=z["input_delta"]
    adjusted=np.maximum(delta,0.)*f+np.minimum(delta,0.)*r
    errors=[np.abs(h-z["trace"]).max()]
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
    extras={k:z[k] for k in ("touched","trace")}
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
    # Start the main comparison first. Keep the largest batches apart.
    main=[j for j in new if j[0] in ("primary","replication")]
    rest=[j for j in new if j not in main]
    with ProcessPoolExecutor(max_workers=3) as batch:
        fut=[batch.submit(run,j) for j in main+rest]
        for j in jobs:
            if j not in new:
                run(j)
        for task in as_completed(fut):
            task.result()
    print("Finished",len(jobs),"conditions",flush=True)


"""Cache compact trajectories with budget, geometry and receptor diagnostics."""
import time
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import numpy as np
from transport_colab import FILES,ROOT
import transport as c
from unittest.mock import patch
from functools import partial
import vesicle_audit
import transport_audit
from ramified_score import evaluate


def provenance(job):
    stage,case,dose,radius,groups=job
    exclude={"tools/ramified_score.py"}
    if case in c.BASELINES:
        exclude.add("tools/transport.py")
    if case=="original_on":
        exclude.add("tools/competition.py")
    if case=="original_on":
        exclude.add("tools/vesicle.py")
    files=[k for k in FILES if k not in exclude]
    if dose:
        files.append(f"results/priority60/fields/field_{dose}_100.npz")
    return dict(cohort=stage,case=case,dose=dose,radius=radius,groups=list(groups),
                quantiles=stage in c.PAIRED,sources={k:sha256((ROOT/k).read_bytes()).hexdigest() for k in files})


def verify(z,job):
    stage,case,dose,radius,groups=job
    with patch.object(vesicle_audit,"switches",partial(transport_audit.switches,mode=case)):
        row=vesicle_audit.audit(z,(stage,"silent" if case=="silent" else "vesicle",dose,radius,groups))
    limit="APL"
    scale={"tight":.65,"loose":1.5}.get(case,1.)
    measures=("actin","motors","polymer_free","motor_free","request","approved",
              "inserted","recycled","mobilized","ready","internal")
    for name in measures:
        x=z[name]
        if not np.isfinite(x).all() or x.min() < -1.e-8:
            raise ArithmeticError(name)
    errors=[z["competition_error"]]
    def same(x,y):
        errors.append(float(np.max(np.abs(x-y))))
    for bound,free in (("actin","polymer_free"),("motors","motor_free")):
        same(z[bound].sum(-1)+z[free],1.)
    size=np.concatenate((np.linalg.norm(z["tips"]-z["soma"][:,None],axis=-1),z["length"]),axis=-1)
    delta=np.diff(size,axis=0)
    if (delta-z["approved"]).max()>1.e-8:
        raise ArithmeticError("Growth above approved length")
    row["capped_slides"]=z["capped_slides"]
    same(z["inserted"],np.maximum(delta,0.).sum(-1))
    same(z["recycled"],np.maximum(-delta,0.).sum(-1))
    same(z["ready"]+z["internal"]+size[:-1].sum(-1),240.)
    raw=z["request"]
    ask=z["original"]
    S=z["stimulus"]
    g,h=c.CASES[case]
    # Independent allocation check. At a binding pool every unsatisfied
    # request must receive the same normalized share of weighted demand.
    A=z["approved"]
    E=z["engaged"]
    if (E<0.).any() or (E-z["motors"]).max()>1.e-10:
        raise ArithmeticError("unbound motor activity")
    if (raw<ask-1.e-9).any() or (raw>(1.+g)*ask+1.e-9).any():
        raise ArithmeticError("invalid transport gain")
    if not g or case=="refill":
        same(raw,ask)
    if (raw[ask==0.]!=0.).any():
        raise ArithmeticError("growth without a positive request")
    factor=1.+4.*g*E.sum(2) if case!="fixed" else np.ones_like(z["ready"])
    same(factor,z["supply_factor"])
    initial=np.minimum(3.,240.-size[0].sum(-1))
    previous=np.concatenate([initial[None],z["ready"][:-1]-z["inserted"][:-1]])
    internal=240.-size[:-1].sum(-1)-previous
    same(z["mobilized"],np.minimum(internal,np.maximum(3.-previous,0.)*(-np.expm1(-5./60*factor))))
    go=raw.copy()
    if "A" in limit:
        go=np.minimum(go,1.2*scale*z["actin"])
    if "P" in limit:
        go=np.minimum(go,1.5*scale*z["motors"])
    if "L" in limit:
        same(z["ready"][1:],z["ready"][:-1]-z["inserted"][:-1]+z["mobilized"][1:])
        same(z["internal"][1:],z["internal"][:-1]+z["recycled"][:-1]-z["mobilized"][1:])
        if (z["inserted"]-z["ready"]).max()>1.e-7:
            raise ArithmeticError("membrane overdraw")
        same(go,z["need"])
        same(A.sum(2),np.minimum(go.sum(2),z["ready"]))
        weight=go*(1.+8.*h*S*S)
        active=go>A+1.e-10
        denom=(active*weight).sum(2)
        k=(active*A).sum(2)/np.maximum(denom,1.e-30)
        k=np.where(denom>0.,k,1.)
        same(A,np.minimum(go,k[...,None]*weight))
        go=A
    if not np.isfinite(errors).all():
        raise ArithmeticError("invalid allocation")
    if max(errors)>1.e-8:
        raise ArithmeticError("budget check "+str(max(errors)))
    if np.any(z["approved"]>raw+1.e-10):
        raise ArithmeticError("new extension")
    x=z["actin"][:120,:,:6]
    y=z["motors"][:120,:,:6]
    def top(a):
        return float((a.max(2)/a.sum(2)).mean())
    row.update(first10_initial=float(ask[:120].sum((0,2)).mean()),
               first10_need=float(z["need"][:120].sum((0,2)).mean()),
               first10_mobilized=float(z["mobilized"][:120].sum(0).mean()),
               first10_factor=float(factor[:120].mean()),
               first10_boosted=float(((A[:120]-ask[:120])>1.e-8).sum()/max(1,(ask[:120]>0.).sum())),
               budget_error=float(max(errors)),first10_requested=float(raw[:120].sum((0,2)).mean()),
               first10_approved=float(go[:120].sum((0,2)).mean()),
               first10_inserted=float(z["inserted"][:120].sum(0).mean()),
               first10_recycled=float(z["recycled"][:120].sum(0).mean()),
               actin_share=top(x),motor_share=top(y),
               membrane_binding=float((z["approved"][:120].sum(-1)>=z["ready"][:120]-1.e-8).mean()) if "L" in limit else 0.)
    return row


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
    print(dst.stem,*(int(m[k].sum()) for k in ("leaders","hit30","hit60","lost")),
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
                                  "approved","ready","internal","inserted","recycled","mobilized","stimulus","need","original","engaged","supply_factor")}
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
    new.sort(key=lambda j: (0 if j[1]=="coupled" and j[0] in ("primary","replication") else
                            1 if j[0]=="primary" else 2 if j[0] in ("paired","freshpairs") and j[1]=="coupled" else 3))
    with ProcessPoolExecutor(max_workers=2) as batch:
        fut=[batch.submit(run,j) for j in new]
        for j in jobs:
            if j not in new:
                run(j)
        for task in as_completed(fut):
            task.result()
    print("Finished",len(jobs),"conditions",flush=True)

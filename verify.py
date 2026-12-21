"""Check archived bytes, notebook sources, endpoint counts and optional analyses."""
import argparse
import base64
import csv
import hashlib
import json
import lzma
import math
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
A=ROOT/"manuscript/contact_feedback/analysis"
R=ROOT/"model/results/contact"


def require(ok,detail):
    if not ok:
        raise ValueError(detail)


def records(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_files():
    lines=(ROOT/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
    for line in lines:
        checksum,path=line.split("  ",1)
        require(hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==checksum,path)
    print(len(lines),"files verified against SHA256SUMS.txt")
    clean=json.loads((R/"contact_colab.ipynb").read_text(encoding="utf8"))
    run=json.loads((R/"Contact-dependent stabilization - Colab.ipynb").read_text(encoding="utf8"))
    for a,b in zip(clean["cells"],run["cells"],strict=True):
        require(a["cell_type"]==b["cell_type"] and "".join(a["source"])=="".join(b["source"]),
                "Notebook cell mismatch")
        require(not any(o["output_type"]=="error" for o in b.get("outputs",[])),"Execution failed")
    unpack=next("".join(c["source"]) for c in clean["cells"] if c["metadata"]["id"]=="source")
    embedded=json.loads(lzma.decompress(base64.b64decode(unpack.split('"""')[1])))
    for k,v in embedded.items():
        require((ROOT/"model"/k).read_text(encoding="utf8")==v,k)
    print(len(embedded),"notebook inputs verified")


def outcomes():
    minima=records(A/"minima.csv")
    aggregate=records(R/"summary.csv")
    ablation=records(R/"ablation.csv")
    time=records(R/"time.csv")
    dwell=records(R/"dwell.csv")
    require((len(minima),len(aggregate),len(ablation),len(time),len(dwell))==
            (1344,29,8,2163,576),"Missing observations")
    for sampler,cases in (("standard",("original_on","both","contact")),
                          ("matched",("both","anchor","broadcast","contact"))):
        for case in cases:
            x=[r for r in minima if r["sampler"]==sampler and r["case"]==case]
            require(len(x)==len({(r["group"],r["cell"]) for r in x})==192,"Repeated cell")
            if sampler=="standard":
                summary=[r for r in aggregate if r["case"]==case and r["cohort"] in ("primary","replication")]
            else:
                summary=[r for r in ablation if r["case"]==case]
            holds=[]
            for end,key in ((10,"leaders"),(30,"held30"),(60,"held60")):
                total=sum(float(r[f"min_gain_{end}_um"])>=5.-1.e-8 and
                          float(r[f"min_margin_{end}_um"])>=2.-1.e-8 for r in x)
                require(total==sum(int(r[key]) for r in summary),(sampler,case,key))
                if sampler=="standard":
                    point,=[r for r in time if r["case"]==case and float(r["min"])==end]
                    require(int(point["held_from_8"])==total,case)
                holds.append(total)
            if sampler=="standard":
                arrivals=[float(r["first_contact_min"] or 60) for r in dwell if r["case"]==case]
                mean=sum(float(r["rmst60"])*int(r["n_cells"]) for r in summary)/192.
                require(len(arrivals)==192 and abs(sum(arrivals)/192.-mean)<1e-9,case)
            print(sampler,case,"uninterrupted counts at minutes 10, 30 and 60", *holds)

    # Compare identities only when both members of a pair meet the same
    # continuous-lead criterion. A failed lead carries no arm label.
    for end, expected in ((10,[151,17,21,1,2]),(30,[137,2,47,1,5]),(60,[99,0,63,6,24])):
        paired={}
        for row in minima:
            if row["sampler"]!="standard" or row["case"] not in ("original_on","contact"):
                continue
            key=(row["group"],row["cell"])
            held=(float(row[f"min_gain_{end}_um"])>=5.-1.e-8 and
                  float(row[f"min_margin_{end}_um"])>=2.-1.e-8)
            paired.setdefault(key,{})[row["case"]]=row["candidate_at_8"] if held else None
        counts=[0]*5
        for pair in paired.values():
            a,b=pair["original_on"],pair["contact"]
            if a is not None and b is not None:
                counts[0 if a==b else 1]+=1
            elif a is not None:
                counts[2]+=1
            elif b is not None:
                counts[3]+=1
            else:
                counts[4]+=1
        require(counts==expected,("Table 4",end,counts))
        print("Table 4 at minute",end,"same, different, priority only, contact only, neither",*counts)
    for case in ("selective","uniform"):
        cells=[r for r in records(A/"uniform_cells.csv") if int(r["radius"])==60 and r["case"]==case]
        require(len(cells)==192 and sum(float(r["rmst60"])<=30 for r in cells)==182,
                ("Table 3 matched arrivals",case))


def compare(source,new):
    a,b=records(source),records(new)
    require(len(a)==len(b) and len(a)>0,source)
    for x,y in zip(a,b):
        require(x.keys()==y.keys(),source)
        for key in x:
            if x[key]!=y[key]:
                require(math.isclose(float(x[key]),float(y[key]),abs_tol=1.e-8,rel_tol=1.e-9),
                        (source,key,x[key],y[key]))
    print("Reproduced",source.name,len(a),"rows")


def analysis(out):
    out.mkdir(parents=True,exist_ok=False)
    import numpy as np
    for script in ("robustness.py","family.py"):
        subprocess.run([sys.executable,"-B",str(A/script),"--output",str(out)],check=True)
    sys.path.insert(0,str(A))
    import radius, uniform, progression
    prior=progression.summarize(A/"progression_cells.csv",ROOT/"model/results")
    progression.write(out/"progression.csv",prior)
    branch=records(A/"ramification.csv")
    for dose,stage in ((0,"control"),(10000,"primary")):
        with np.load(ROOT/f"model/results/ramified/runs/{stage}_branch_{dose}_60_245.npz",
                     allow_pickle=False) as x:
            lengths=x["length"]
        section=[r for r in branch if int(r["dose"])==dose]
        np.testing.assert_array_equal([int(r["seconds"]) for r in section],np.arange(721)*5)
        for key,flag in (("total",lengths>0.),("visible",lengths>=2.)):
            np.testing.assert_array_equal([float(r[key]) for r in section],6+flag.sum((1,2))/64.)
    print("Both ramification curves match the archived daughter lengths.")
    density=records(A/"density.csv")
    profiles=records(A/"density_profiles.csv")
    require(len(density)==4*8*721 and len(profiles)==4*8*7,"Density rows")
    density_by_site={(r["condition"],r["protein"],r["group"],int(r["seconds"])):r for r in density}
    require(len(density_by_site)==len(density),"Duplicate density records")
    for row in profiles:
        site=(row["condition"],row["protein"],row["group"],60*int(row["minute"]))
        require(math.isclose(float(row["bin10"]),float(density_by_site[site]["near_tip"]),abs_tol=1.e-10),site)
    print("Checked every distal density bin against the corresponding time course.")
    radius.HERE=out
    radius.summarize(records(A/"radius_cells.csv"))
    uniform.HERE=out
    uniform.summarize(records(A/"uniform_cells.csv"))
    audits=records(A/"uniform_audit.csv")
    require(len(audits)==3 and all(abs(float(r["max_error"]))<1e-10 and
            abs(float(r["resource_error"]))<1e-8 for r in audits),"Uniform-control audit")
    for name in ("progression","threshold_sensitivity","factorial","family","radius_summary","radius_effects",
                 "uniform_summary","uniform_effects"):
        compare(A/(name+".csv"),out/(name+".csv"))
    sys.path.insert(0,str(ROOT/"model/tools"))
    import contact_verify
    contact_verify.cloud_check(contact_verify.table("summary"))
    print("Checked all 119 aggregate quantities against the executed notebook.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rescore",type=Path,help="Recompute analytical tables in a new directory")
    args=p.parse_args()
    verify_files()
    outcomes()
    if args.rescore:
        analysis(args.rescore.resolve())

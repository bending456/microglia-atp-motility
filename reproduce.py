"""Recompute the simulation conditions from model sources in this archive.

The output directory must be new. A short verification run uses eight cells.
The --all option regenerates 31 trajectory archives, four radius controls
and three uniform-inhibition controls. The archived results remain untouched.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  PYTHONUTF8="1", MPLBACKEND="Agg")


def compiler(work):
    """Use a user-selected C compiler or the first C99 compiler available."""
    options = [os.getenv("CC"), "gcc", "cc", "zig"]
    if os.name == "nt" and os.getenv("LOCALAPPDATA"):
        options.append(str(Path(os.environ["LOCALAPPDATA"]) /
                           "MicrogliaModels/validation-build/ziglang/zig.exe"))
    cc = next((shutil.which(name) for name in options if name and shutil.which(name)), None)
    if not cc:
        raise RuntimeError("Install a C99 compiler and set CC to its executable path.")
    commands = [cc] + (["cc"] if Path(cc).stem == "zig" else [])
    library = work / ("hierarchy.dll" if os.name == "nt" else "hierarchy.so")
    os.environ.update(CC=cc, MORPHO_KERNEL=str(library))
    # The downstream kernels compile on demand into the system's local cache.
    subprocess.run(commands + ["-std=c99", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                               "tools/hierarchy_expression.c", "-lm", "-o", str(library)],
                   check=True, cwd=work)
    print("Compiled the signal library with", Path(cc).name, flush=True)


def reference(job):
    """Generate the old trajectories and summary needed by the contact analyses."""
    import numpy as np
    import contact as model
    import contact_analysis as analysis
    import contact_run
    import stability_run

    stage, case, dose, radius, groups = job
    if case == "both":
        stability_run.run(job)
    elif case == "original_on":
        z = model.simulate(case, dose, radius, groups, quantiles=stage in model.PAIRED)
        np.savez_compressed(model.path(job), groups=np.array(groups),
                            meta=json.dumps(contact_run.provenance(job), sort_keys=True),
                            **{k:z[k] for k in ("soma", "tips", "enabled", "expr", "caps")})
    else:
        raise ValueError(case)
    with np.load(model.path(job), allow_pickle=False) as saved:
        data = {k:saved[k] for k in ("soma","tips","length","angle") if k in saved}
        extra = {k:float(saved[k]) if k in saved else "" for k in ("ca_sd","top_share")}
    scores = analysis.evaluate(data, groups)
    leader = analysis.score(data["tips"], data["soma"])["leader"]
    scores.update(analysis.persistence(data["tips"], data["soma"], leader))
    totals = {k:int(x.sum()) if k in (*analysis.COUNTS, "n2024_arrival") else
              (np.nanmean(x) if np.isfinite(x).any() else np.nan) for k,x in scores.items()}
    return dict(cohort=stage,case=case,dose=dose,radius=radius,
                n_preps=len(groups),n_cells=8*len(groups),**totals,**extra)


def launch(work, full):
    import numpy as np
    import scipy
    import contact as model
    import contact_analysis as analysis
    import contact_run, contact_alignment, contact_motion, contact_ablation
    import contact_verify, contact_cloudcheck
    import priority60_fields as fields
    from unittest.mock import patch
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__)
    if full:
        jobs = list(model.design())
    else:
        jobs = [(stage, case, dose, radius, model.FIRST[:1])
                for stage, case, dose, radius, _ in model.design()
                if stage in ("primary","control") or (stage=="paired" and case=="broadcast")]
    for dose in sorted({dose or 100 for _,_,dose,_,_ in jobs}):
        fields.prepare((dose,100))
    rows = []
    for i,job in enumerate(jobs, 1):
        dst = model.path(job)
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/{len(jobs)}]", dst.stem, flush=True)
        if job[1] in model.BASELINES:
            rows.append(reference(job))
        else:
            contact_run.run(job)
    out = work / "results" / "stability" / "summary.csv"
    with out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not full:
        with patch.object(model,"design",lambda:iter(jobs)):
            short, preps, audits, _ = analysis.collect()
            analysis.write("summary",short,analysis.HEADER)
            analysis.write("preparations",preps,analysis.HEADER)
            analysis.write("audit",audits,analysis.HEADER)
        print("Six-case smoke test completed. Group 245 only.")
        return
    analysis.main()
    contact_alignment.main()
    contact_motion.main()
    # Two follow-up cases in the second cohort complete the component comparison.
    contact_ablation.compare()
    contact_cloudcheck.check()
    contact_verify.cloud_check(contact_verify.local())
    source = ROOT / "manuscript/contact_feedback/analysis"
    out = work.parent / "manuscript/contact_feedback/analysis"
    for script in ("robustness.py", "family.py"):
        subprocess.run([sys.executable,"-B",str(source / script),"--archives",str(work / "results"),
                        "--output",str(out)],check=True)
    # Each script resolves model sources and results relative to its own location.
    for script in ("example.py", "radius.py", "uniform.py"):
        shutil.copy2(source / script,out / script)
        subprocess.run([sys.executable,"-B",str(out / script)],check=True)
    shutil.copy2(source.parent / "plot_paper.py",out.parent / "plot_paper.py")
    print("Completed 31 core, four radius and three uniform-inhibition conditions in", work.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Six cases using eight cells each")
    mode.add_argument("--density", action="store_true", help="Earlier unbranched receptor density experiment")
    mode.add_argument("--all", action="store_true", help="Run all 38 conditions")
    parser.add_argument("--output", type=Path, required=True, help="Path to a new directory")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Do not disable assertions in this reproduction run.")
    dest = args.output.resolve()
    if dest.is_relative_to(ROOT / "model") or dest.is_relative_to(ROOT / "manuscript"):
        raise SystemExit("Choose a fresh output directory outside the archived input subtrees.")
    dest.mkdir(parents=True, exist_ok=False)
    work = dest / "model"
    shutil.copytree(ROOT/"model", work, ignore=shutil.ignore_patterns("*.csv","*.log","__pycache__"))
    compiler(work)
    if args.density:
        relative = Path("manuscript/contact_feedback/analysis/density.py")
        script = dest / relative
        script.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, script)
        subprocess.run([sys.executable,"-B",str(script),"--rerun"],check=True)
        return
    sys.path.insert(0,str(work / "tools"))
    launch(work,args.all)


if __name__ == "__main__":
    main()

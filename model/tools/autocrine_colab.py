"""Make the self-contained autocrine ATP notebook for a Colab CPU."""
from base64 import b64encode
from hashlib import sha256
import json
import lzma
from textwrap import wrap

import numpy as np

from membrane_compare_colab import SETUP, BUILD
from ramified_colab import ROOT, FILES as RAMIFIED_FILES, COUNTS, MEANS, HEADER, PREP, METRICS
from p2feedback_colab import LAUNCH

OUT = ROOT/"results/autocrine"
NOTEBOOK = OUT/"autocrine_colab.ipynb"
FILES = RAMIFIED_FILES+["tools/autocrine.py", "tools/autocrine_field.py", "tools/autocrine_field.c"]
TUPLES = ("original_on", "branch", "mixed")

INTRO = """# How does microglial ATP release affect approach to a focal source?

Select a CPU runtime and choose **Runtime → Run all**. The primary stage tests release from the soma, tips or both at a 10 mM external ATP source. The second stage compares the branching model without release and the mixed release model on fresh preparations. The final control uses zero external ATP. All somata start 60 µm from the source center.

Each preparation contains eight simulated cells. The model advances every 5 seconds for 60 minutes. The notebook embeds source code and parameters, compiles the C kernels and computes the fields and trajectories in the runtime. Each case prints a summary and saves both aggregate and preparation data in the runtime directory. No Drive access or downloads are required.

The `original_on` model uses the original arm-priority rule. The `branch` model uses local feedback and secondary branching without ATP release. Calcium from the last interval controls release from a common store. Emitted ATP diffuses and produces ADP outside the emitting cell. Each cell senses only its own contribution and the external field. The mixed case splits release equally between soma and tips. Weak and strong scale the mixed release and store by 0.25 and 4. These are exploratory assumptions. See autocrine_field.py in the embedded source.

For each branching case, the extra line reports the first-minute mean added ADP in nM at the soma and at primary tips. The last three numbers divide the primary-tip increment by origin. In the zero-source control, distance and contact refer to the nominal source location. Its study-specific speed averages preparations with eligible cells and is undefined if none qualify.
"""

DRIVER = '''import csv
import sys
import time
sys.path.insert(0, "tools")
import numpy as np
import scipy
import priority60_fields as fields
from autocrine import simulate, COLAB_CASES, FIRST, FRESH
from ramified_score import evaluate

stage = sys.argv[1]
groups = tuple(FRESH if stage == "replication" else FIRST)
dose, radius = (0 if stage == "control" else 10000), 60
cases = tuple(COLAB_CASES[stage])
assert cases and len(set(cases)) == len(cases)
print(f"{stage} | preparations {groups[0]}–{groups[-1]} | {8*len(groups)} cells | {radius} µm")
print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | SciPy {scipy.__version__}")
fields.prepare((dose, 100))
field = fields.load(dose, 100)
if dose == 10000:
    for a, reference in zip((field.atp, field.adp), _PROBES_):
        np.testing.assert_allclose(a[::120, [2, 40, 60, 120]], reference, atol=1.e-10, rtol=1.e-9)
else:
    assert dose == 0 and not field.atp.any() and not field.adp.any()
print("Field checks passed")
counts, means = _COUNTS_, _MEANS_
header = ("case", "uM", "radius", *counts, *means)
print(",".join(header))
start = time.perf_counter()
baseline = None
with open(stage+"_summary.csv", "w", newline="") as sf, open(stage+"_preparations.csv", "w", newline="") as pf:
    summary, prep = csv.writer(sf), csv.writer(pf)
    summary.writerow(header)
    prep.writerow(["case", "uM", "radius", "group", *counts, *means])
    for case in cases:
        data = simulate(case, dose, radius, groups)
        current = (data["soma"], data["tips"][0], data["expr"], data["caps"])
        if baseline is None:
            baseline = tuple(a.copy() for a in current)
        for a, b in zip(current, baseline):
            np.testing.assert_array_equal(a, b)
        if "mass_error" in data:
            assert np.max(data["mass_error"]) < 1.e-8
        metrics = evaluate(data, groups)
        m = {k:np.asarray(metrics[k]) for k in counts+means}
        for k, values in m.items():
            no_speed = dose == 0 and k == "v2024_arrival"
            if (values.shape != (len(groups),) or np.isinf(values).any()
                    or (not no_speed and np.isnan(values).any())):
                raise ValueError(f"Invalid metric {k} in {case} at {dose} µM")
            if k in counts and (np.any(values < 0.) or np.any(values != values.astype(int))):
                raise ValueError(f"Invalid counts in {k}")
        totals = [int(m[k].sum()) for k in counts]
        avg = [float(np.nanmean(m[k])) if np.isfinite(m[k]).any() else np.nan for k in means]
        if dose == 0:
            print("Preparations with eligible speed", int(np.isfinite(m["v2024_arrival"]).sum()), "of", len(groups))
        summary.writerow([case, dose, radius, *totals, *avg])
        for i, group in enumerate(groups):
            prep.writerow([case, dose, radius, group, *(m[k][i] for k in counts+means)])
        sf.flush()
        pf.flush()
        print(case, dose, radius, *totals, *(f"{x:.8f}" for x in avg), sep=",", flush=True)
        if "sources" in data:
            adp = data["sources"][:12,:,:,:,1]*1000.
            means_by_source = adp[:,:,1:7].mean(axis=(0,1,2))
            print("  First minute added ADP (nM)  soma / primary / from soma, same tip, other tips",
                  *[round(float(v),6) for v in (adp[:,:,0].sum(-1).mean(),
                                                means_by_source.sum(),*means_by_source)],flush=True)
            if not dose:
                assert not np.any(data["flux"])
        if stage == "primary" and case in _TUPLES_:
            for i, group in enumerate(groups):
                values = tuple(int(m[k][i]) if k in counts else round(float(m[k][i]), 10) for k in _PREP_)
                print(f"  {case} {group} {values}")
        del data, metrics, m
print("Finished", stage, "in", round(time.perf_counter()-start, 1), "s")
'''


def driver():
    with np.load(ROOT/"results/priority60/fields/field_10000_100.npz") as f:
        probes = [f[k][::120, [2, 40, 60, 120]].tolist() for k in ("a", "b")]
    code = DRIVER.replace("_PROBES_", json.dumps(probes))
    for name, values in (("COUNTS", COUNTS), ("MEANS", MEANS), ("TUPLES", TUPLES), ("PREP", PREP)):
        code = code.replace("_"+name+"_", repr(values))
    compile(code, "autocrine_run.py", "exec")
    return code


def build():
    files = {name: (ROOT/name).read_text(encoding="utf8") for name in FILES}
    for name, content in files.items():
        if name.endswith(".py"):
            compile(content, name, "exec")
    packed = lzma.compress(json.dumps(files, ensure_ascii=False).encode("utf8"))
    encoded = "\n".join(wrap(b64encode(packed).decode(), 100))
    setup = SETUP.replace("_HASH_", sha256(packed).hexdigest()).replace("_PAYLOAD_", encoded)
    build_code = BUILD.replace("check=True, cwd=work", "check=True, timeout=300, cwd=work")
    launch = LAUNCH.replace("feedback_run.py", "autocrine_run.py").replace("_DRIVER_", '"""'+driver()+'"""')
    cells = []
    for key, body in (
            ("question", INTRO), ("source", setup), ("compile", build_code), ("driver", launch),
            ("metrics", METRICS),
            ("primary", '# Preparation tuples give leaders, hit30, hit60, joint60 and rmst60 in that order.\nrun_stage("primary")'),
            ("replication", '# Independent starting cells at 10 mM and 60 µm\nrun_stage("replication")'),
            ("control", '# No external ATP at the same starting radius\nrun_stage("control")')):
        code = key not in ("question", "metrics")
        cell = dict(cell_type="code" if code else "markdown", metadata={"id": key},
                    source=body.splitlines(keepends=True))
        if code:
            compile(body, key, "exec")
            cell.update(execution_count=None, outputs=[])
        if key == "source":
            cell["metadata"]["cellView"] = "form"
        cells.append(cell)
    notebook = dict(nbformat=4, nbformat_minor=0, cells=cells,
                    metadata=dict(kernelspec=dict(name="python3", display_name="Python 3"),
                                  language_info=dict(name="python")))
    OUT.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf8")
    print(NOTEBOOK, NOTEBOOK.stat().st_size, "bytes")


if __name__ == "__main__":
    build()

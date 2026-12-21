"""Make the self-contained secondary-branching notebook for a Colab CPU."""
from base64 import b64encode
from hashlib import sha256
import json
import lzma
from textwrap import wrap

import numpy as np

from membrane_compare_colab import ROOT, SOURCES, EXTRA, SETUP, BUILD
from p2feedback_colab import LAUNCH

OUT = ROOT/"results/ramified"
NOTEBOOK = OUT/"ramified_colab.ipynb"
FILES = [f"tools/{s}.py" for s in SOURCES+[
    "p2feedback", "ramified", "ramified_geometry", "ramified_signal", "ramified_score"
]]+EXTRA+["tools/ramified_geometry.c", "tools/ramified_signal.c"]
COUNTS = ("leaders", "hit30", "hit60", "joint60", "lost", "births", "pruned", "branch_first")
MEANS = ("rmst60", "early", "advance", "v2024_arrival", "tips10", "tips60")
PREP = ("leaders", "hit30", "hit60", "joint60", "rmst60")
TUPLES = ("original_on", "local", "branch")
HEADER = ("case", "uM", "radius", *COUNTS, *MEANS)

INTRO = """# Does secondary branching change how microglial processes reach ATP?

Select a CPU runtime and choose **Runtime → Run all**. The first two stages test a 10 mM source at 60 µm in the original preparations and a separate set of starting cells. The final stage measures the dose response to 1, 3 and 10 mM at 40 µm in the original preparations.

Each preparation contains eight simulated cells. The model advances every 5 seconds for 60 minutes. The notebook contains all required model source and parameters. It builds the C kernels, solves the ATP and ADP fields and computes the trajectories in the runtime. Each completed case adds a row to the display and saves both summary and preparation data in the runtime directory. No Drive access or downloads are required.
"""

METRICS = """## How to read the results

* **leaders** counts cells with sustained growth leadership during minutes 8–10, scored after the simulation. **hit30** and **hit60** count cells with a tip within 2 µm of the source by each time. **joint60** counts preparations with all eight cells in contact simultaneously at least once by 60 min.
* **lost** counts cells that lost contact after reaching the source. **births** and **pruned** count secondary branch events. **branch_first** counts first contacts attributed to secondary tips. **tips10** and **tips60** give mean tip counts per cell.
* **rmst60** measures mean first contact time in minutes with nonarrivals assigned 60 min. **early** measures mean speed in µm/min over the first 10 min. **advance** measures mean reduction in nearest-tip distance in µm in that interval. **v2024_arrival** gives the study-specific speed in µm/min.
"""

DRIVER = '''import csv
import sys
import time
sys.path.insert(0, "tools")
import numpy as np
import scipy
import priority60_fields as fields
from ramified import simulate, COLAB_CASES, FIRST, FRESH
from ramified_score import evaluate

stage = sys.argv[1]
groups = tuple(FRESH if stage == "replication" else FIRST)
doses, radius = ((1000, 3000, 10000), 40) if stage == "speed" else ((10000,), 60)
cases = tuple(COLAB_CASES[stage])
assert cases and len(set(cases)) == len(cases)
print(f"{stage} | preparations {groups[0]}–{groups[-1]} | {8*len(groups)} cells | {radius} µm")
print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | SciPy {scipy.__version__}")
for dose in doses:
    fields.prepare((dose, 100))
    field = fields.load(dose, 100)
    if dose == 10000:
        for a, reference in zip((field.atp, field.adp), _PROBES_):
            np.testing.assert_allclose(a[::120, [2, 40, 60, 120]], reference, atol=1.e-10, rtol=1.e-9)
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
    for dose in doses:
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
                if values.shape != (len(groups),) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid metric {k} in {case} at {dose} µM")
                if k in counts and (np.any(values < 0.) or np.any(values != values.astype(int))):
                    raise ValueError(f"Invalid counts in {k}")
            totals = [int(m[k].sum()) for k in counts]
            avg = [float(m[k].mean()) for k in means]
            summary.writerow([case, dose, radius, *totals, *avg])
            for i, group in enumerate(groups):
                prep.writerow([case, dose, radius, group, *(m[k][i] for k in counts+means)])
            sf.flush()
            pf.flush()
            print(case, dose, radius, *totals, *(f"{x:.8f}" for x in avg), sep=",", flush=True)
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
    compile(code, "ramified_run.py", "exec")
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
    launch = LAUNCH.replace("feedback_run.py", "ramified_run.py").replace("_DRIVER_", '"""'+driver()+'"""')
    cells = []
    for key, body in (
            ("question", INTRO), ("source", setup), ("compile", build_code), ("driver", launch),
            ("metrics", METRICS),
            ("primary", '# Preparation tuples give leaders, hit30, hit60, joint60 and rmst60 in that order.\nrun_stage("primary")'),
            ("replication", '# Independent starting cells at 10 mM and 60 µm\nrun_stage("replication")'),
            ("speed", '# Dose response at 40 µm\nrun_stage("speed")')):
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

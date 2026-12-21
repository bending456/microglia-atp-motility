"""Build the self-contained Google Colab CPU check for local P2Y12 feedback."""
from base64 import b64encode
from hashlib import sha256
import json
import lzma
from textwrap import wrap

import numpy as np

from membrane_compare_colab import ROOT, SOURCES, EXTRA, SETUP, BUILD

OUT = ROOT/"results/p2feedback/feedback_colab.ipynb"

INTRO = """# Can local P2Y12 feedback guide an arm without assigned priority?

Use **Runtime → Run all** on a CPU runtime. The first comparison uses the original 64 simulated cells at a 10 mM source and a starting radius of 60 µm. A second simulation tests 128 new cells at that same source and radius. The last cell checks the dose response at 40 µm in the original 64 cells.

Each preparation contains eight cells with six arms each. The simulations advance in 5 s steps for an hour. Each stage writes a summary and the individual preparation scores to the runtime directory as cases finish. The notebook includes model source and parameters. It requires no Drive access or external downloads.
"""

METRICS = """## How to read the results

* **leaders** counts cells whose same arm gained ≥5 µm and exceeded the next largest gain by ≥2 µm at every sample from minute 8 through 10. This retrospective measure is independent of any priority assignment.
* **hit30, hit60** count cells with any tip within 2 µm of the source by that minute. **joint60** counts preparations with all eight cells in contact simultaneously at least once by minute 60.
* **rmst60** is mean time in minutes to first contact, assigning 60 minutes to nonarrivals. **early** measures all-tip mean speed in µm/min over the first ten minutes. **advance** gives the mean reduction in nearest-tip distance in µm over the same interval. **v2024_arrival** applies the original 30 min study tracking rule in µm/min.
* **near_pct** and **other_pct** are percentages of the first 120 steps when the initially closest arm or its five siblings, respectively, had permission to move. A permitted arm can still be stationary.
"""

DRIVER = '''import csv
import sys
import time
sys.path.insert(0, "tools")
import numpy as np
import scipy
import priority60_fields as fields
from p2feedback import simulate, COLAB_CASES
from membrane_compare_score import evaluate

stage = sys.argv[1]
groups = tuple(range(601, 617)) if stage == "replication" else tuple(range(245, 253))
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
counts = ("leaders", "hit30", "hit60", "joint60")
means = ("rmst60", "early", "advance", "v2024_arrival", "near_pct", "other_pct")
keys = ("case", "uM", "radius", *counts, *means)
print(",".join(keys))
start = time.perf_counter()
baseline = None
with open(stage+"_summary.csv", "w", newline="") as sf, open(stage+"_preparations.csv", "w", newline="") as pf:
    summary = csv.writer(sf)
    summary.writerow(keys)
    detail = None
    for dose in doses:
        for case in cases:
            data = simulate(case, dose, radius, groups)
            tips, soma, enabled = data["tips"], data["soma"], data["enabled"]
            current = (soma, tips[0], data["expr"])
            if baseline is None:
                baseline = tuple(a.copy() for a in current)
            for a, b in zip(current, baseline):
                np.testing.assert_array_equal(a, b)
            if "mass_error" in data:
                assert np.max(data["mass_error"]) < 1.e-8
            assert enabled.shape == (720, len(soma), 6) and np.isin(enabled, [0, 1]).all()
            score = evaluate(tips, soma, groups)
            closest = np.linalg.norm(tips[0], axis=-1).argmin(1)
            active = enabled[:120].mean(0)*100.
            near = active[np.arange(len(soma)), closest]
            score["near_pct"] = near.reshape(-1,8).mean(1)
            score["other_pct"] = ((active.sum(1)-near)/5.).reshape(-1,8).mean(1)
            totals = [int(score[k].sum()) for k in counts]
            avg = [float(score[k].mean()) for k in means]
            summary.writerow([case, dose, radius, *totals, *avg])
            if detail is None:
                detail = csv.writer(pf)
                detail.writerow(["case", "uM", "radius", "group", *score])
            for i, prep in enumerate(groups):
                detail.writerow([case, dose, radius, prep, *(v[i] for v in score.values())])
            sf.flush()
            pf.flush()
            print(case, dose, radius, *totals, *(f"{x:.8f}" for x in avg), sep=",", flush=True)
            if stage == "primary" and case in ("original_on", "membrane_off", "local"):
                for i, prep in enumerate(groups):
                    values = [*(int(score[k][i]) for k in counts), round(float(score["rmst60"][i]), 10)]
                    print(f"  {case} {prep} {tuple(values)}")
print("Finished", stage, "in", round(time.perf_counter()-start, 1), "s")
'''

LAUNCH = '''# Use a clean Python process for each stage and display each row immediately.
import threading
driver = _DRIVER_
(work/"feedback_run.py").write_text(driver, encoding="utf8")
def run_stage(stage, limit_seconds=3600):
    command = [sys.executable, "-B", "-u", "feedback_run.py", stage]
    with subprocess.Popen(command, cwd=work, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, encoding="utf8") as proc:
        timed_out = threading.Event()
        def stop():
            if proc.poll() is None:
                timed_out.set()
                proc.kill()
        timer = threading.Timer(limit_seconds, stop)
        timer.start()
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
            code = proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
        if timed_out.is_set():
            raise TimeoutError(f"{stage} exceeded {limit_seconds} s. Completed rows remain in {work}.")
        if code:
            raise RuntimeError(f"{stage} failed. See the preceding output.")
    print(f"Saved {stage}_summary.csv and {stage}_preparations.csv in {work}")
'''


def build():
    names = [f"tools/{s}.py" for s in SOURCES+["p2feedback"]]+EXTRA
    files = {p: (ROOT/p).read_text(encoding="utf8") for p in names}
    for name, content in files.items():
        if name.endswith(".py"):
            compile(content, name, "exec")
    packed = lzma.compress(json.dumps(files, ensure_ascii=False).encode("utf8"))
    encoded = "\n".join(wrap(b64encode(packed).decode(), 100))
    setup = SETUP.replace("_HASH_", sha256(packed).hexdigest()).replace("_PAYLOAD_", encoded)
    with np.load(ROOT/"results/priority60/fields/field_10000_100.npz") as field:
        probes = [field[k][::120, [2, 40, 60, 120]].tolist() for k in ("a", "b")]
    driver = DRIVER.replace("_PROBES_", json.dumps(probes))
    compile(driver, "feedback_run.py", "exec")
    launch = LAUNCH.replace("_DRIVER_", '"""'+driver+'"""')
    build_code = BUILD.replace("check=True, cwd=work", "check=True, timeout=300, cwd=work")
    cells = []
    for key, body in (
            ("question", INTRO), ("source", setup), ("compile", build_code), ("driver", launch),
            ("metrics", METRICS),
            ("primary", '# Preparation tuples give leaders, hit30, hit60, joint60 and rmst60 in that order.\nrun_stage("primary")'),
            ("replication", '# Fresh preparations 601–616, 10 mM at 60 µm\nrun_stage("replication")'),
            ("speed", '# Preparations 245–252, 1, 3 and 10 mM at 40 µm\nrun_stage("speed")')):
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
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf8")
    print(OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    build()

"""Build a self-contained CPU notebook for the paired 10 mM comparison."""
from base64 import b64encode
from hashlib import sha256
import json
import lzma
from pathlib import Path
from textwrap import wrap

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/membrane_compare/priority_colab.ipynb"
SOURCES = """
run_focal run_mechanics run_receptor uncertainty_design uncertainty_wall
tip_screen uncertainty_ensemble arm_screen stress_mechanics screen_receptor
hierarchy_focal audit_markov check_averaging hierarchy_analysis challenge_response
turnover_field turnover_rates turnover_focal exposure_field exposure_motion
exposure_focal kinematics_motion directed_limits_motion physical_motor
exposure_observer recruitment_motion recruitment_focal physical_focal
kinematics_archives kinematics_replay directed_limits_replay kinematics_observer
directed_limits_observer directed_limits_tails physical_stats physical_replay_sensing
physical_replay clear_focal clear_geometry clear_audit_kernel clear_choice
mech_design mech_runs mech_batch priority60_fields priority60 emergence_motion
emergence_signal emergence_metrics emergence_summary emergence_run
membrane_compare_run membrane_compare_score
""".split()
EXTRA = """
migration/vendor/p2x_markov.py migration/vendor/ca_cascade.py migration/migration_model.py
group_migration/group_model.py group_migration/tissue2d.py group_migration/morpho.py
group_migration/tnf_scenarios.py group_migration/receptor_field.py group_migration/time_average.py
migration/sensing_fit.json migration/vendor/ca_params.json migration/vendor/fitted_params.json
tools/hierarchy_expression.c tools/arm_signals.c tools/emergence_signal.c
tools/sensitivity_kernels.c tools/clear_geometry.c results/leader_refit/locked.json
""".split()

INTRO = """# Can membrane dynamics replace arm priority?

Choose a CPU runtime and **Run all**. The notebook solves the ATP and ADP field, compiles the C99 kernels and advances six arms per cell every 5 seconds for 60 minutes. The five simulations share the same eight preparations (245–252), each with eight cells at 60 µm from a 10 mM ATP source.

The first two rows use the original signaling model. The next two include diffusion, tip retention, membrane exchange and changing surface area. The last row also sets every arm's speed limit to 6 µm/min. “On” gives the locally favored arm priority. “Off” disables the selector and reserved growth.

The model sources and parameters are embedded. No Drive mount, external downloads, saved trajectories or precomputed scores are required. The files and generated CSVs stay in a temporary runtime directory. Colab's bundled NumPy, SciPy and C compiler are sufficient.
"""

SETUP = '''#@title Unpack model source and parameters
import base64, hashlib, json, lzma, os, pathlib, shutil, subprocess, sys, tempfile
work = pathlib.Path(tempfile.mkdtemp(prefix="microglia-"))
packed = base64.b64decode("""
_PAYLOAD_
""")
assert hashlib.sha256(packed).hexdigest() == "_HASH_"
files = json.loads(lzma.decompress(packed))
for name, source in files.items():
    path = (work/name).resolve()
    assert path.is_relative_to(work) and path.suffix in {".py", ".c", ".json"}
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(source.encode("utf8"))
print("Extracted", len(files), "files to", work)
'''

BUILD = '''# Compile the original signal library. The geometry and membrane libraries build on demand.
env = os.environ.copy()
env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           PYTHONUTF8="1", LOCALAPPDATA=str(work/"cache"))
if os.name == "nt":
    cc = pathlib.Path(os.environ["LOCALAPPDATA"])/"MicrogliaModels/validation-build/ziglang/zig.exe"
    command, library = [str(cc), "cc"], work/"hierarchy.dll"
else:
    cc = shutil.which("gcc") or shutil.which("cc")
    command, library = [cc], work/"hierarchy.so"
env.update(CC=str(cc), MORPHO_KERNEL=str(library))
subprocess.run(command + ["-std=c99", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                          "tools/hierarchy_expression.c", "-lm", "-o", str(library)],
               check=True, cwd=work, env=env)
print("Compiler", cc)
'''

RUN = '''# Recompute all trajectories in a clean process. The five rows appear as they finish.
driver = """
import csv, sys, time
sys.path.insert(0, "tools")
import numpy as np, scipy
from membrane_compare_run import CORE, FIRST, simulate
from membrane_compare_score import evaluate
import priority60_fields as fields
print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__)
fields.prepare((10000, 100))
field = fields.load(10000, 100)
for array, reference in zip((field.atp, field.adp), _PROBES_):
    np.testing.assert_allclose(array[::120, [2, 40, 60, 120]], reference, atol=1.e-10, rtol=1.e-9)
print("ATP and ADP checks passed")
cols = ["model", "lead", "hit30", "hit60", "joint", "rmst", "early", "advance", "v2024"]
fmt = "{:<15}" + "{:>8}"*8
print(fmt.format(*cols))
rows, details = [], []
start = time.perf_counter()
for case in CORE:
    data = simulate((case, 10000, 60, FIRST))
    current = (data["soma"], data["tips"][0], data["expr"])
    if not rows:
        baseline = current
    for a, b in zip(current, baseline):
        np.testing.assert_array_equal(a, b)
    if "mass_error" in data:
        assert data["mass_error"] < 1.e-8
    score = evaluate(data["tips"], data["soma"], FIRST)
    totals = [int(score[k].sum()) for k in ("leaders", "hit30", "hit60", "joint60")]
    means = [float(score[k].mean()) for k in ("rmst60", "early", "advance", "v2024_arrival")]
    print(fmt.format(case, *totals, *(f"{x:.3f}" for x in means)), flush=True)
    rows.append(dict(zip(cols, (case, *totals, *means))))
    for i, prep in enumerate(FIRST):
        details.append(dict(model=case, group=prep, **{k:v[i] for k,v in score.items()}))
for filename, records in [("summary.csv", rows), ("preparations.csv", details)]:
    with open(filename, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
print("Finished all five cases in", round(time.perf_counter()-start, 1), "s")
"""
(work/"compare.py").write_text(driver, encoding="utf8")
with subprocess.Popen([sys.executable, "-B", "-u", "compare.py"], cwd=work, env=env,
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8") as proc:
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait():
        raise RuntimeError("Simulation failed. See output above.")
print("Saved summary.csv and preparations.csv in", work)
'''

NOTES = """## Reading the table

* **lead** counts cells where one arm gained at least 5 µm and stayed at least 2 µm ahead in growth at every sample from minutes 8–10.
* **hit30** and **hit60** count cells out of 64 reaching within 2 µm by each time. **joint** counts preparations out of eight in which all eight cells were in contact at once by 60 min.
* **rmst** is mean time to first contact in minutes, counting nonarrivals at 60 min.
* **early** is all-tip mean speed in µm/min during the first 10 min. **advance** is mean reduction in nearest-tip distance in µm over those 10 min. **v2024** uses the original study-specific 30 min arrival tracking rule in µm/min.
"""


def build():
    paths = [f"tools/{s}.py" for s in SOURCES]+EXTRA
    files = {p: (ROOT/p).read_text(encoding="utf8") for p in paths}
    packed = lzma.compress(json.dumps(files, ensure_ascii=False).encode("utf8"))
    encoded = "\n".join(wrap(b64encode(packed).decode(), 100))
    setup = SETUP.replace("_HASH_", sha256(packed).hexdigest()).replace("_PAYLOAD_", encoded)
    with np.load(ROOT/"results/priority60/fields/field_10000_100.npz") as field:
        probes = [field[k][::120, [2, 40, 60, 120]].tolist() for k in ("a", "b")]
    run = RUN.replace("_PROBES_", json.dumps(probes))
    cells = []
    for key, body in (("goal", INTRO), ("source", setup), ("compile", BUILD),
                      ("compute", run), ("metrics", NOTES)):
        code = key not in ("goal", "metrics")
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

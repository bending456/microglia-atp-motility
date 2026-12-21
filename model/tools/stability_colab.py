"""Make the self-contained cytoskeletal stabilization and inhibition notebook for a Colab CPU."""
from base64 import b64encode
from hashlib import sha256
import json
import lzma
from textwrap import wrap

import numpy as np

from membrane_compare_colab import SETUP, BUILD
from transport_colab import (ROOT, FILES as TRANSPORT_FILES, COUNTS as OLD_COUNTS,
                             MEANS, METRICS as OLD_METRICS, EXTRA)
from p2feedback_colab import LAUNCH

OUT = ROOT/"results/stability"
NOTEBOOK = OUT/"stability_colab.ipynb"
FILES = TRANSPORT_FILES+["tools/stability.py"]
TUPLES = ("original_on", "coupled", "local", "inhibition", "both")
BUDGETS = ("coupled", "local", "inhibition", "both", "silent")
LOCAL = BUDGETS
COUNTS = OLD_COUNTS + ("held30", "held60")
HEADER = ("case", "uM", "radius") + COUNTS + MEANS + EXTRA
PREP = ("leaders", "held30", "held60", "hit30", "hit60", "joint60", "rmst60")

INTRO = """# Can local stabilization and long-range inhibition sustain a leading arm?

Choose a CPU runtime and **Runtime → Run all**. Colab unpacks the embedded source and parameters, compiles the C kernels and simulates each case. Each stage prints results and saves summary and preparation CSVs in the runtime directory. No external data or Drive mount is required.

Each preparation contains eight simulated cells. In the main comparison, stationary somata start 60 µm from a 10 mM focal ATP source. Each simulation lasts one hour in 5 s steps.

* **Primary cohort.** Compare five models on 64 cells. Only `original_on` assigns priority. The previous `coupled` model includes P2Y₁₂ feedback, calcium-dependent vesicle release, branching, retraction, resource competition, active motor transport and preferential membrane delivery. The `local` case adds cytoskeletal stabilization on primary shafts. The `inhibition` case adds a signal from other arms that curbs primary extension. The `both` case includes both additions.
* **Replication.** Repeat `original_on`, `coupled` and `both` on 128 fresh cells.
* **Matched sampling.** Compare `coupled` and `both` on the first 64 cells with identical receptor sampling quantiles.
* **Zero ATP.** Run both additions without an external ATP source in the `silent` case. Distances and contacts refer to the nominal source position.

The model checks the ATP stored, released and replenished in each cell, including its somatic, reserve and docked stores. It also checks the maximum resource budget error. The new rules are exploratory assumptions. Leadership is scored only after simulation.
"""
METRICS = OLD_METRICS + """
* **held30** and **held60** count cells in which the same primary arm meets the leadership rule at every 5 s sample from minute 8 through minute 30 or 60. A qualifying arm must gain at least 5 µm since stimulation and exceed the next largest gain by at least 2 µm. A single break ends continuity, even if that arm later regains the lead.
"""

DRIVER = '''import csv
import sys
import time
sys.path.insert(0, "tools")
import numpy as np
import scipy
import priority60_fields as fields
from autocrine_field import POOL, DT
from stability import simulate, COLAB_CASES, FIRST, FRESH
from ramified_score import evaluate
from emergence_metrics import score


def persistence(data, n, leaders):
    # Trailing windows alone cannot distinguish a regained lead from a continuous lead.
    tips, soma = data["tips"], data["soma"]
    assert tips.shape == (721, 8*n, 6, 2) and soma.shape == (8*n, 2)
    length = np.linalg.norm(tips - soma[:, None], axis=-1)
    gain = length - length[:1]
    second = np.sort(gain, axis=2)[:, :, -2:-1]
    qualifies = (gain >= 5. - 1.e-8) & (gain - second >= 2. - 1.e-8)
    expected = score(tips, soma)["leader"]
    early = qualifies[96:121].all(axis=0)
    np.testing.assert_array_equal(early, expected[:, None] == np.arange(6))
    np.testing.assert_array_equal(early.any(axis=1).reshape(n, 8).sum(axis=1), leaders)
    def held(last):
        same = qualifies[96:last+1].all(axis=0)
        return same.any(axis=1).reshape(n, 8).sum(axis=1)
    short, long = held(360), held(720)
    assert np.all(long <= short) and np.all(short <= leaders)
    return dict(held30=short, held60=long)



def check_stores(data, case, n):
    pool, flow, refill = (np.asarray(data[k]) for k in ("pool", "flux", "refill"))
    assert pool.shape == (721, 8*n) and flow.shape == (720, 8*n, 13)
    assert refill.shape == (720, 8*n)
    for x in (pool, flow, refill):
        assert np.isfinite(x).all() and x.min() >= -1.e-10
    assert pool.max() <= 1.+1.e-12
    np.testing.assert_allclose(pool[0], 1., atol=1.e-12, rtol=0.)
    if case in _LOCAL_:
        soma, reserve, docked = (np.asarray(data[k]) for k in ("somatic", "reserve", "docked"))
        assert soma.shape == reserve.shape == pool.shape
        assert docked.shape == (*pool.shape, 12)
        for x in (soma, reserve, docked):
            assert np.isfinite(x).all() and x.min() >= -1.e-12
        tips = reserve+docked.sum(-1)
        assert max(soma.max(), tips.max()) <= .5+1.e-12
        np.testing.assert_allclose(soma+tips, pool, atol=1.e-12, rtol=0.)
    balance = np.diff(pool, axis=0)*POOL + DT*flow.sum(-1) - refill
    error = float(np.max(np.abs(balance)))
    if error > 1.e-8:
        raise ValueError(f"{case} failed the release and refill check ({error})")
    print("Store checks passed", case, f"max balance error {error:.3e}", flush=True)


def check_resources(data, case):
    error = np.asarray(data["competition_error"])
    if error.ndim != 0 or not np.isfinite(error) or not 0. <= float(error) < 1.e-8:
        raise ValueError(f"Invalid resource mass balance in {case} ({error})")
    print("Corrected collision slides", case, data["capped_slides"], flush=True)
    print("Resource checks passed", case, "max budget error", repr(float(error)), flush=True)


def local_metrics(data, n):
    ca = np.asarray(data["local_ca"])[:120, :, :6]
    flow = np.asarray(data["flux"])[:120, :, 1:7]
    assert ca.shape == flow.shape == (120, 8*n, 6)
    assert np.isfinite(ca).all() and np.isfinite(flow).all() and (flow >= 0.).all()
    spread = ca.std(axis=-1, ddof=0)
    total = flow.sum(axis=-1)
    eligible = total > 0.
    ratio = np.divide(flow.max(axis=-1), total, out=np.zeros_like(total, dtype=float), where=eligible)

    def average(cols):
        valid = eligible[:, cols]
        return (float(spread[:, cols].mean()), float(ratio[:, cols][valid].mean()) if valid.any() else 0.)

    return average(slice(None)), [average(slice(8*i, 8*i+8)) for i in range(n)]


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
header = _HEADER_
print(",".join(header))
start = time.perf_counter()
baseline = None
with open(stage+"_summary.csv", "w", newline="") as sf, open(stage+"_preparations.csv", "w", newline="") as pf:
    summary, prep = csv.writer(sf), csv.writer(pf)
    summary.writerow(header)
    prep.writerow(["case", "uM", "radius", "group", *counts, *means, *_EXTRA_])
    for case in cases:
        data = simulate(case, dose, radius, groups, quantiles=(stage == "paired"))
        current = (data["soma"], data["tips"][0], data["expr"], data["caps"])
        if baseline is None:
            baseline = tuple(a.copy() for a in current)
        for a, b in zip(current, baseline):
            np.testing.assert_array_equal(a, b)
        if "mass_error" in data:
            assert np.max(data["mass_error"]) < 1.e-8
        metrics = evaluate(data, groups)
        metrics.update(persistence(data, len(groups), metrics['leaders']))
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
        if case in _LOCAL_:
            check_stores(data, case, len(groups))
            if case in _BUDGETS_:
                check_resources(data, case)
            local, by_group = local_metrics(data, len(groups))
        else:
            local = ("", "")
            by_group = [local]*len(groups)
        summary.writerow([case, dose, radius, *totals, *avg, *local])
        for i, group in enumerate(groups):
            prep.writerow([case, dose, radius, group, *(m[k][i] for k in counts+means), *by_group[i]])
        sf.flush()
        pf.flush()
        display = [f"{x:.8f}" if x != "" else "" for x in (*avg, *local)]
        print(case, dose, radius, *totals, *display, sep=",", flush=True)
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
    for name, values in (("COUNTS", COUNTS), ("MEANS", MEANS), ("TUPLES", TUPLES), ("PREP", PREP),
                         ("LOCAL", LOCAL), ("BUDGETS", BUDGETS), ("EXTRA", EXTRA), ("HEADER", HEADER)):
        code = code.replace("_"+name+"_", repr(values))
    compile(code, "stability_run.py", "exec")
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
    launch = LAUNCH.replace("feedback_run.py", "stability_run.py").replace("_DRIVER_", '"""'+driver()+'"""')
    cells = []
    for key, body in (
            ("question", INTRO), ("source", setup), ("compile", build_code), ("driver", launch),
            ("metrics", METRICS),
            ("primary", '# Preparation tuples give leaders, held30, held60, hit30, hit60, joint60 and rmst60 in that order.\nrun_stage("primary")'),
            ("replication", '# Independent starting cells at 10 mM and 60 µm\nrun_stage("replication")'),
            ("paired", '# Match receptor quantiles in the original preparations\nrun_stage("paired")'),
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

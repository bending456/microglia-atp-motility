"""Make the self-contained contact-dependent stabilization notebook for a Colab CPU."""
from base64 import b64encode
from hashlib import sha256
import json
import lzma
from textwrap import wrap

import numpy as np

from membrane_compare_colab import SETUP, BUILD
from stability_colab import ROOT, FILES as PREVIOUS_FILES
from p2feedback_colab import LAUNCH

OUT = ROOT/"results/contact"
NOTEBOOK = OUT/"contact_colab.ipynb"
FILES = PREVIOUS_FILES + ["tools/contact.py"]
LOCAL = ("both", "contact", "anchor")
COUNTS = ("leaders", "held30", "held60", "hit30", "hit60", "at60", "lost",
          "joint60", "branch_first", "births", "pruned")
MEANS = ("rmst60", "early", "advance", "v2024_arrival", "tips10", "tips60")
HEADER = ("case", "uM", "radius") + COUNTS + MEANS
PREP = ("leaders", "held30", "held60", "hit30", "hit60", "at60", "lost", "rmst60")

INTRO = """# Can contact-dependent stabilization preserve a leading microglial arm?

Choose a CPU runtime and **Runtime → Run all**. The notebook unpacks the model and parameters, compiles the C kernels, computes the ATP and ADP fields and simulates each condition. It prints results and writes summary and preparation CSV files in the runtime directory. No Drive mount or external data are required.

In each preparation eight simulated cells start 60 µm from a focal 10 mM ATP source. Somata remain fixed. Each simulation lasts one hour in 5 s steps.

| Case | Mechanism |
| --- | --- |
| `original_on` | Original model with explicit priority |
| `both` | P2Y₁₂ feedback with local cytoskeletal stabilization and long-range inhibition |
| `contact` | Previous model plus contact-dependent resistance to withdrawal and stronger inhibition of other arms |
| `anchor` | Previous model plus contact-dependent resistance to withdrawal alone |

The primary cohort compares all four cases in 64 cells. Replication compares the first three in 128 additional cells. Only the original model assigns priority. The two contact variants assume an adhesive patch within 2 µm of the ATP source. A primary tip or a daughter entering that patch can trigger the response in its arm. The patch is a modeling assumption. We measure leadership from the resulting trajectories.
"""

METRICS = """## Interpreting the columns

* **leaders**, **held30** and **held60** count cells where the same primary arm meets both criteria every 5 s from minute 8 through minute 10, 30 or 60, respectively. Its gain must be at least 5 µm from baseline and at least 2 µm greater than the next highest gain. A single missed sample ends continuity.
* **hit30** and **hit60** count cells that have had any primary or live daughter within 2 µm of the source by the indicated minute. **at60** counts cells in contact at minute 60. **lost** counts cells that lost contact at least once. **joint60** counts preparations where all eight cells made contact simultaneously at least once.
* **branch_first**, **births** and **pruned** count cells where a daughter reached the source first, branch births and branch losses, respectively. **tips10** and **tips60** give mean numbers of tips per cell.
* **rmst60** gives mean first contact in minutes with nonarrivals counted at 60. **early** gives mean speed in µm/min and **advance** the mean decrease in nearest-tip distance in µm over the first ten minutes. **v2024_arrival** gives the study-specific speed in µm/min.
* Preparation tuples report leaders, held30, held60, hit30, hit60, at60, lost and rmst60, in that order.
"""

DRIVER = '''import csv
import sys
import time
sys.path.insert(0, "tools")
import numpy as np
import scipy
import priority60_fields as fields
from autocrine_field import POOL, DT
from contact import simulate, COLAB_CASES, FIRST, FRESH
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


stage = sys.argv[1]
groups = tuple(FRESH if stage == "replication" else FIRST)
dose, radius = 10000, 60
cases = tuple(COLAB_CASES[stage])
assert cases and len(set(cases)) == len(cases)
print(f"{stage} | preparations {groups[0]}–{groups[-1]} | {8*len(groups)} cells | {radius} µm")
print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | SciPy {scipy.__version__}")
fields.prepare((dose, 100))
field = fields.load(dose, 100)
for a, reference in zip((field.atp, field.adp), _PROBES_):
    np.testing.assert_allclose(a[::120, [2, 40, 60, 120]], reference, atol=1.e-10, rtol=1.e-9)
print("Field checks passed")
counts, means = _COUNTS_, _MEANS_
header = _HEADER_
print(",".join(header))
start = time.perf_counter()
baseline = None
with open(stage+"_summary.csv", "w", newline="") as sf, open(stage+"_preparations.csv", "w", newline="") as pf:
    summary, prep = csv.writer(sf), csv.writer(pf)
    summary.writerow(header)
    prep.writerow(["case", "uM", "radius", "group", *counts, *means])
    for case in cases:
        data = simulate(case, dose, radius, groups, quantiles=False)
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
            if values.shape != (len(groups),) or not np.isfinite(values).all():
                raise ValueError(f"Invalid metric {k} in {case} at {dose} µM")
            if k in counts and (np.any(values < 0.) or np.any(values != values.astype(int))):
                raise ValueError(f"Invalid counts in {k}")
        totals = [int(m[k].sum()) for k in counts]
        avg = [float(m[k].mean()) for k in means]
        if case in _LOCAL_:
            check_stores(data, case, len(groups))
            check_resources(data, case)
        summary.writerow([case, dose, radius, *totals, *avg])
        for i, group in enumerate(groups):
            prep.writerow([case, dose, radius, group, *(m[k][i] for k in counts+means)])
        sf.flush()
        pf.flush()
        display = [f"{x:.8f}" for x in avg]
        print(case, dose, radius, *totals, *display, sep=",", flush=True)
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
    for name, values in (("COUNTS", COUNTS), ("MEANS", MEANS), ("PREP", PREP),
                         ("LOCAL", LOCAL), ("HEADER", HEADER)):
        code = code.replace("_"+name+"_", repr(values))
    compile(code, "contact_run.py", "exec")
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
    launch = LAUNCH.replace("feedback_run.py", "contact_run.py").replace("_DRIVER_", '"""'+driver()+'"""')
    cells = []
    for key, body in (
            ("question", INTRO), ("source", setup), ("compile", build_code), ("driver", launch),
            ("metrics", METRICS),
            ("primary", '# 64 starting cells across eight preparations\nrun_stage("primary")'),
            ("replication", '# 128 new cells across sixteen preparations\nrun_stage("replication")')):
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

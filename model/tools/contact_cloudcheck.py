"""Check the saved contact-dependent stabilization Colab run against local aggregates.

Run from model/ with Python -B. Use --partial while Colab or local jobs run.
The executed notebook is parsed as text only and is never executed here.
"""
import argparse
import base64
import csv
from hashlib import sha256
import json
import lzma
import math
import re

from contact_colab import ROOT, OUT, NOTEBOOK, FILES, HEADER, COUNTS, MEANS, PREP, LOCAL

RUN = OUT/"Contact-dependent stabilization - Colab.ipynb"


def read_notebook(path):
    cells = json.loads(path.read_text(encoding="utf8"))["cells"]
    index = {cell["metadata"]["id"]:cell for cell in cells}
    if len(index) != len(cells):
        raise ValueError(f"Repeated cell ID in {path}")
    return index


def notebook():
    """Check the saved source, embedded archive and all project file contents."""
    source = read_notebook(NOTEBOOK)
    executed = read_notebook(RUN)
    if list(source) != list(executed):
        raise ValueError("Executed and generated notebook cell lists differ")
    output = {}
    for key, cell in executed.items():
        if (source[key]["cell_type"] != cell["cell_type"] or
                "".join(source[key]["source"]) != "".join(cell["source"])):
            raise ValueError(f"Notebook source changed in {key}")
        blocks = cell.get("outputs", [])
        if any(o["output_type"] == "error" for o in blocks):
            raise ValueError(f"Colab error in {key}")
        output[key] = "".join("".join(o.get("text", [])) for o in blocks)
    unpack = "".join(executed["source"]["source"])
    packed = base64.b64decode(unpack.split('"""')[1])
    digest = sha256(packed).hexdigest()
    if f'hexdigest() == "{digest}"' not in unpack:
        raise ValueError("Embedded source checksum mismatch")
    files = json.loads(lzma.decompress(packed))
    if set(files) != set(FILES):
        raise ValueError(f"Wrong embedded files {set(files)^set(FILES)}")
    changed = [p for p in FILES if files[p] != (ROOT/p).read_text(encoding="utf8")]
    if changed:
        raise ValueError(f"Embedded and local source files differ {changed}")
    print(f"Verified source cells and {len(files)} project files, SHA256 {digest}")
    return output


def numbers(fields, values):
    result = dict(zip(fields, map(float,values), strict=True))
    for k, val in result.items():
        if not math.isfinite(val) or (k in COUNTS and (val < 0. or not val.is_integer())):
            raise ValueError(f"Invalid {k} value {val}")
    if not result["held60"] <= result["held30"] <= result["leaders"]:
        raise ValueError("Uninterrupted persistence counts exceed initial leaders")
    if not result["hit30"] <= result["hit60"] or result["at60"] > result["hit60"] or result["lost"] > result["hit60"]:
        raise ValueError("Inconsistent contact counts")
    return result


def colab_rows(stage, text, cases, groups, partial):
    dose, radius = 10000, 60
    expected = [(stage, case, dose, radius) for case in cases]
    completed = f"Finished {stage} in " in text
    if not completed and not partial:
        raise ValueError(f"Waiting for {stage} completion. Try --partial.")
    rows, preps = {}, {}
    for line in text.splitlines():
        line = line.strip()
        columns = line.split(",")
        if columns[0] in cases:
            key = stage, columns[0], int(columns[1]), int(columns[2])
            if key not in expected or key in rows:
                raise ValueError(f"Unexpected or duplicate Colab row {line}")
            if key[1] in LOCAL:
                for prefix in (f"Store checks passed {key[1]} max balance error ",
                               f"Resource checks passed {key[1]} max budget error "):
                    errors = [float(s.strip()[len(prefix):]) for s in text.splitlines()
                              if s.strip().startswith(prefix)]
                    if len(errors) != 1 or not 0. <= errors[0] < 1.e-8:
                        raise ValueError(f"Missing or invalid check for {key} ({prefix})")
            rows[key] = numbers(COUNTS+MEANS, columns[3:])
            continue
        match = re.fullmatch(r"(\w+) (\d+) \(([\d., ]+)\)", line)
        if match is not None:
            key = match[1], int(match[2])
            if key[0] not in cases or key[1] not in groups or key in preps:
                raise ValueError(f"Unexpected or duplicate preparation {line}")
            preps[key] = numbers(PREP, match[3].split(","))
    if rows and ("Field checks passed" not in text or ",".join(HEADER) not in text):
        raise ValueError(f"Missing field checks or header in {stage}")
    if completed and list(rows) != expected:
        raise ValueError(f"Unexpected model order or missing rows for {stage} {set(expected)-set(rows)}")
    # Also validate printed tuples internally, keeping the CSV aggregate-only.
    for case in cases:
        tuples = [preps[case,g] for g in groups if (case,g) in preps]
        if len(tuples) != len(groups):
            if completed:
                raise ValueError(f"Missing preparation output for {case}")
            continue
        for metric in PREP:
            total = sum(p[metric] for p in tuples)
            if metric not in COUNTS:
                total /= len(groups)
            value = rows[stage,case,10000,60][metric]
            if abs(value-total) > (0. if metric in COUNTS else 5.1e-9):
                raise ValueError(f"Preparation and aggregate differ for {case} {metric}")
    print(stage, len(rows), "of", len(expected), "aggregate rows,", len(preps), "preparation tuples")
    return rows


def check(partial=False):
    output = notebook()
    from contact import COLAB_CASES, FIRST, FRESH
    cloud = {}
    for stage, groups in (("primary", FIRST), ("replication", FRESH)):
        cloud.update(colab_rows(stage, output[stage], COLAB_CASES[stage], groups, partial))
    local = {}
    path = OUT/"summary.csv"
    if not path.exists() and partial:
        print("No local summary.csv yet")
        return
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["cohort"], row["case"], int(row["dose"]), int(row["radius"])
            if key not in cloud:
                continue
            if key in local:
                raise ValueError(f"Duplicate local summary {key}")
            fields = tuple(cloud[key])
            local[key] = numbers(fields, [row[k] for k in fields])
    missing = set(cloud)-set(local)
    if missing and not partial:
        raise ValueError(f"Missing local summaries {sorted(missing)}")
    rows = []
    for key, values in cloud.items():
        if key not in local:
            continue
        cohort, case, dose, radius = key
        for metric, colab in values.items():
            windows = local[key][metric]
            decimals = 0 if metric in COUNTS else 8
            agree = colab == float(f"{windows:.{decimals}f}")
            rows.append(dict(cohort=cohort, case=case, dose=dose, radius=radius, metric=metric,
                             colab=colab, windows=windows, difference=colab-windows,
                             decimal_places=decimals,
                             agrees_at_display_precision=agree))
    if not rows:
        print("No paired rows available yet")
        return
    with (OUT/"colab_check.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    mismatch = [r for r in rows if not r["agrees_at_display_precision"]]
    print(len(local), "paired runs,", len(rows), "paired values,", len(mismatch), "differences at displayed precision")
    for metric in COUNTS+MEANS:
        errors = [abs(r["difference"]) for r in mismatch if r["metric"] == metric]
        if errors:
            print(metric, len(errors), "differences, maximum absolute", max(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true")
    check(parser.parse_args().partial)

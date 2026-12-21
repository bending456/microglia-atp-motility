"""Reproduce the two external workbook summaries with Python 3.9+ and openpyxl.

Run python extract_workbooks.py to download and check the original .xlsx files.
Set --cache DIR to use local copies or --output FILE to change the output path.
The program never opens any manuscript file or model result.
"""
import argparse
import csv
import hashlib
import io
import os
from pathlib import Path
from statistics import mean, median
import tempfile
import urllib.request

from openpyxl import load_workbook

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"
SOURCES = {
    "Bras2026": (
        "PMC13680361.1/41467_2026_77787_MOESM7_ESM.xlsx",
        "8fea7c558c449d81c84d2c0bd32fe9153401df61ab7fe6ca438de0bcf7e26e03",
        "10.1038/s41467-026-77787-4",
    ),
    "Wu2024": (
        "PMC11471772.1/41467_2024_53218_MOESM10_ESM.xlsx",
        "a5ca05f2be2a1448df72cccee5e38a46dd0220e01c43c900a1d5b2adcec3e9dc",
        "10.1038/s41467-024-53218-0",
    ),
}
HEADER = ("study", "panel", "group", "measurement", "unit", "observational_unit",
          "n", "mice", "mean", "median", "events", "percent", "doi")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def fetch(key, cache):
    relative, digest, _ = SOURCES[key]
    path = cache / Path(relative).name
    if path.exists():
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(BASE + relative, timeout=90) as stream:
            raw = stream.read()
    require(hashlib.sha256(raw).hexdigest() == digest, "Unexpected source file " + str(path))
    if not path.exists():
        path.write_bytes(raw)
    print("Verified", key, digest)
    return load_workbook(io.BytesIO(raw), read_only=True, data_only=True)


def bras(wb):
    # Each group has two mice. The workbook provides fields or clusters, no mouse IDs.
    main = list(wb["Figure 2i,j,k,l,m,n"].values)
    supplement = list(wb["Suppl. Fig.2d, g, h, i"].values)
    # First data column and heading row below use Excel's one-based coordinates.
    for panel, rows, col, heading, outcome, unit, obs, ns in [
        ("2i", main, 2, 5, "Integrated P2Y12R signal", "AU", "field", (10, 12)),
        ("2j", main, 6, 5, "P2Y12R cluster area", "µm²", "cluster", (137, 137)),
        ("2k", main, 10, 5, "P2Y12R signal within cluster", "AU", "cluster", (137, 137)),
        ("S2d", supplement, 3, 6, "P2Y12R cluster density", "clusters/µm²", "field", (10, 12)),
    ]:
        for j, (group, n) in enumerate(zip(("Saline", "LPS"), ns), col - 1):
            require(rows[heading-1][j].strip() == group, "Group mismatch in " + panel)
            vals = [r[j] for r in rows[heading:] if r[j] is not None]
            require(len(vals) == n and all(isinstance(x, (int, float)) for x in vals),
                    "Observation count or type mismatch in " + panel)
            yield ("Bras2026", panel, group, outcome, unit, obs, n, 2,
                   f"{mean(vals):.8f}", f"{median(vals):.8f}", "", "", SOURCES["Bras2026"][2])


def wu_row(panel, group, outcome, n, mice, count):
    return ("Wu2024", panel, group, outcome, "%", "axonal node", n, mice,
            "", "", count, f"{100 * count / n:.4f}", SOURCES["Wu2024"][2])


def wu(wb):
    table = list(wb["4c"].values)
    require(table[0][1:3] == ("With Wrapping", "Without Wrapping"), "Unexpected 4c headers")
    counts = {}
    # The 4c control includes 21 nodes. Do not infer its animal n from the 26 nodes in 2b.
    for (group, yes, no), expected, mice in zip(table[1:4], ("Ctrl", "PSB0739", "NPPB"),
                                                ("", 11, 4)):
        require(group == expected, "Unexpected 4c group")
        counts[group] = (yes, yes + no)
        yield wu_row("4c", group, "Wrapping within 1 h", yes + no, mice, yes)
    # Count unique nodes with a contact across 5–60 min. No assumptions about arm identity.
    for panel, group, start_col, n, mice in [
        ("2b", "Untreated (2b)", 3, 26, 11),
        ("4a", "PSB0739", 3, 21, 11),
        ("4f", "NPPB", 2, 9, 4),
    ]:
        rows = list(wb[panel].values)
        require(list(rows[0][start_col-1:]) == list(range(1, n+1)), "Unexpected node IDs")
        frames = [r for r in rows[1:] if r[0] in range(5, 61, 5)]
        require([r[0] for r in frames] == list(range(5, 61, 5)), "Missing time point")
        scores = [r[start_col-1:] for r in frames]
        require(all(x in (0, 1, 2) for row in scores for x in row), "Unexpected node score")
        peak = [max(v) for v in zip(*scores)]
        wrapped = peak.count(2)
        if group in counts:
            require(counts[group] == (wrapped, n), "Figure 4c does not match " + panel)
        yield wu_row(panel, group, "Any contact at 5–60 min", n, mice, sum(v >= 1 for v in peak))
        yield wu_row(panel, group, "Any wrapping at 5–60 min", n, mice, wrapped)
        yield wu_row(panel, group, "Wrapping at minute 60", n, mice, scores[-1].count(2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(os.getenv("LOCALAPPDATA", tempfile.gettempdir())) / "MicrogliaModels" / "ExternalData"
    parser.add_argument("--cache", type=Path, default=default)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().with_name("workbook_summary.csv"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, process in [("Bras2026", bras), ("Wu2024", wu)]:
        book = fetch(key, args.cache)
        try:
            rows.extend(process(book))
        finally:
            book.close()
    with args.output.open("w", encoding="utf-8", newline="") as out:
        csv.writer(out).writerows([HEADER] + rows)
    print("Wrote", len(rows), "summaries to", args.output)


if __name__ == "__main__":
    main()

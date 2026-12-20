"""Compare regenerated model outputs with 39 reference CSVs and optional review tables.

Use --model PATH_TO_MODEL after following REPRODUCE_LEADER_CONTROLS.md.
Read-only. Requires only the Python standard library. Run before redrawing figures.
"""
import argparse
import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
# Explicit lists keep the verification set fixed even if either folder is incomplete.
SOURCES = (
    ("priority60", "priority60_", "calcium_balance cells contrasts course paired "
     "preparations solver speed summary"),
    ("priority60/tracking", "tracking_", "by_dose contrast scores"),
    ("leader_refit", "refit_", "alternatives alternatives_preparations cells comparisons "
     "fresh fresh_paired fresh_preparations original_27 preparations ranges screen signed "
     "speed summary training"),
    ("leader_budget", "budget_", "cells paired preparations sensitivity sensitivity_cells "
     "sensitivity_original sensitivity_preparations summary"),
    ("leader_review", "", "dose_by_preparation dose_contrasts endpoints probability_check"),
)


def tables(model, review_dir):
    for source, prefix, stems in SOURCES:
        directory = model / "results" / source
        if source == "leader_review" and review_dir is not None:
            directory = review_dir
        for stem in stems.split():
            yield directory / (stem + ".csv"), HERE / "source_data" / (prefix + stem + ".csv")


def nonnegative(s):
    try:
        x = Decimal(s)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError("Enter a number for --atol") from exc
    if not x.is_finite() or x < 0:
        raise argparse.ArgumentTypeError("Use a finite nonnegative absolute tolerance")
    return x


def compare_csv(ref, run, atol):
    """Require the same header and order. Return first mismatch or largest numeric delta."""
    maximum = Decimal(0)
    with ref.open("r", encoding="utf-8-sig", newline="") as f, \
         run.open("r", encoding="utf-8-sig", newline="") as g:
        a, b = csv.reader(f, strict=True), csv.reader(g, strict=True)
        header = next(a, None)
        if not header or header != next(b, None):
            return "header mismatch", maximum
        for i, (row, other) in enumerate(zip_longest(a, b), 2):
            if row is None or other is None:
                return f"row count differs at record {i}", maximum
            if len(row) != len(header) or len(other) != len(header):
                return f"unexpected column count at record {i}", maximum
            for field, expected, actual in zip(header, row, other):
                if actual == expected:
                    continue
                try:
                    x, y = Decimal(expected), Decimal(actual)
                except InvalidOperation:
                    pass
                else:
                    if x.is_finite() and y.is_finite():
                        delta = abs(x - y)
                        maximum = max(delta, maximum)
                        if delta <= atol:
                            continue
                return (f"record {i}, {field}, expected {expected!r}, got {actual!r}", maximum)
    return None, maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="Path to the extracted model directory containing results/")
    parser.add_argument("--review-dir", type=Path, help="Alternate directory for the four "
                        "leader_review CSVs if those scoring scripts ran separately")
    parser.add_argument("--extra-dir", type=Path, help="Also check review_*.csv regenerated "
                        "by extract_review_checks.py and extract_review_observers.py")
    parser.add_argument("--atol", type=nonnegative, metavar="NUMBER",
                        help="Allow CSV formatting differences and finite absolute numeric "
                        "differences up to NUMBER. Default requires identical bytes.")
    args = parser.parse_args()
    manifest = HERE / "SHA256SUMS.txt"
    if manifest.exists():
        checks = {path: h for h, path in (line.split("  ", 1)
                  for line in manifest.read_text(encoding="utf-8-sig").splitlines())}
    else:
        checks = None
        print("Figure manifest absent. Comparing to local reference files only.", file=sys.stderr)
    pairs = list(tables(args.model, args.review_dir))
    if args.extra_dir is not None:
        # Preserve expected files even if someone deleted a reference after extraction.
        names = {p.name for p in (HERE / "source_data").glob("review_*.csv")}
        if checks is not None:
            names.update(Path(p).name for p in checks
                         if p.startswith("source_data/review_") and p.endswith(".csv"))
        if not names:
            parser.error("No review_*.csv reference files in source_data or the manifest")
        pairs.extend((args.extra_dir / n, HERE / "source_data" / n) for n in sorted(names))
    identical = equivalent = failed = 0
    for run, ref in pairs:
        try:
            if ref.samefile(run):
                raise ValueError("reference and generated file are the same file")
            expected = sha256(ref.read_bytes()).hexdigest()
            if checks is not None and checks.get("source_data/" + ref.name) != expected:
                raise ValueError("reference CSV differs from the figure manifest or is unlisted")
            if sha256(run.read_bytes()).hexdigest() == expected:
                identical += 1
                continue
            mismatch, maximum = compare_csv(ref, run, args.atol or Decimal(0))
            if mismatch:
                raise ValueError(mismatch)
            if args.atol is None:
                raise ValueError("different bytes but equal CSV values. Retry with --atol 0")
            equivalent += 1
            print(f"CSV match {ref.name}, max absolute numeric difference {maximum}")
        except (OSError, ValueError, csv.Error) as exc:
            failed += 1
            print(f"FAIL {ref.name} versus {run} ({exc})", file=sys.stderr)
    print(f"Compared {identical + equivalent + failed} CSVs. "
          f"{identical} byte-identical, {equivalent} CSV matches, {failed} failures.")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())

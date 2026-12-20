"""Verify saved BDF holdouts before exposing any centered tip coordinates.

Run python -B tools/hierarchy_remote.py from model/. No simulations are run.
The sibling simulation-batches-hierarchy directory holds the original archives.
"""
import csv
import hashlib
from io import BytesIO
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
BATCHES = ROOT.parent / "simulation-batches-hierarchy"
OUT = ROOT / "results" / "hierarchy"
SOURCES = {"gram-crosscheck": (421, 422), "gram": (423, 424)}
RADII = (25, 40, 60)
TAUS = (0, 30)
DOSE, RATIO = 10000, .30
COMMIT = "6c1a17d4db2594c9742e1b2c90735dec8e3a84f4"
VERSION = "8cf566bc91ac6ffc235c4f99146b303c53fd2a18a6d77c83e8b74dab09ba8805"
BUNDLE = "f853aebf39def3a9382ce9a19d77e053af3b75268bf879fdb57fbbdbf8215f3b"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_fields(actual, expected, context):
    for name, value in expected.items():
        if type(actual.get(name)) is not type(value) or actual[name] != value:
            raise ValueError(f"{context}: incorrect {name}")


def filename(case):
    seed, radius, tau = case
    return f"bdf_{seed}_{radius}_{tau}.npz"


def records(folder, seeds):
    """Check the batch declaration and one-to-one coverage of the case grid."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8-sig"))
    requirements = (ROOT / "requirements.txt").read_bytes().replace(b"\r\n", b"\n")
    pins = dict(line.split("==") for line in requirements.decode("utf-8-sig").splitlines() if line)
    runner = manifest["runner"]
    if Path(runner).name != runner or not runner.endswith(".py"):
        raise ValueError(f"{folder}: invalid runner name")
    verify_fields(manifest, dict(tag="v0.8.0", commit=COMMIT, bundle_sha256=BUNDLE,
        check_holdout_version=VERSION, solver="BDF", fast_jacobian=True, errors=[],
        dose_uM=DOSE, adp_ratio=RATIO, requirements_sha256=sha(requirements),
        check_holdout_sha256=sha((ROOT / "tools/check_holdout.py").read_bytes().replace(b"\r\n", b"\n")),
        runner_sha256=sha((folder / runner).read_bytes())), folder)
    env = manifest["environment"]
    if env["packages"] != pins or not env["python"].startswith("3.11."):
        raise ValueError(f"{folder}: environment mismatch")
    expected = {filename(case): case for case in product(seeds, RADII, TAUS)}
    rows = {row["filename"]: row for row in manifest["files"]}
    actual = {path.name for path in folder.glob("*.npz")}
    if len(rows) != len(manifest["files"]) or rows.keys() != expected.keys() or actual != expected.keys():
        raise ValueError(f"{folder}: missing, duplicate or unexpected holdout")
    return {case: rows[name] for name, case in expected.items()}


def initial_tips(seed, soma):
    """Replay only the two-dimensional layout draws in simulate_morpho."""
    rng = np.random.default_rng(seed)
    length = np.maximum(2., 25. + 3.*rng.standard_normal((8, 6)))
    phi = rng.uniform(0., 2.*np.pi, (8, 1)) + 2.*np.pi*np.arange(6)/6.
    phi += .3*rng.standard_normal((8, 6))
    return soma[:, None, :] + length[..., None] * np.stack((np.cos(phi), np.sin(phi)), axis=-1)


def scores(tips):
    """Each soma contributes at most one contact per observation, including 2 µm."""
    d2 = np.sum(tips * tips, axis=-1)
    count = np.any(d2 <= 4., axis=2).sum(axis=1)
    return dict(late_contact_sum=int(count[-120:].sum()), late_mean=float(count[-120:].mean()),
                peak=int(count.max()))


def read_case(folder, case, record):
    """Hash exactly the bytes decoded. Validate times, geometry and contact scores."""
    seed, radius, tau = case
    name = filename(case)
    raw = (folder / name).read_bytes()
    params = dict(seed=seed, radius=radius, tau=tau, dose=DOSE, ratio=RATIO)
    verify_fields(record, dict(filename=name, bytes=len(raw), sha256=sha(raw), **params), name)
    with np.load(BytesIO(raw), allow_pickle=False) as z:
        if sorted(z.files) != sorted(["t", "tips", "soma", *params]):
            raise ValueError(f"{name}: unexpected archive fields")
        for key, value in params.items():
            x = z[key]
            if x.shape or x.dtype.kind not in ("f" if key == "ratio" else "iu") or x.item() != value:
                raise ValueError(f"{name}: invalid {key}")
        t, soma, tips = z["t"], z["soma"], z["tips"]
    for a, shape in ((t, (361,)), (soma, (8, 2)), (tips, (361, 8, 6, 2))):
        if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f"{name}: invalid array")
    if not np.array_equal(t, 5.*np.arange(361)):
        raise ValueError(f"{name}: time grid mismatch")
    theta = np.arange(8)*np.pi/4.
    expected = radius * np.column_stack((np.cos(theta), np.sin(theta)))
    if not np.allclose(soma, expected, rtol=0., atol=1e-11):
        raise ValueError(f"{name}: wrong soma positions or coordinates")
    if not np.allclose(tips[0], initial_tips(seed, soma), rtol=0., atol=1e-11):
        raise ValueError(f"{name}: initial geometry does not match seed")
    length = np.linalg.norm(tips-soma[:, None, :], axis=-1)
    if length.min() < 2.-1e-7 or length.max() > 60.000001 or length.sum(axis=2).max() > 240.000001:
        raise ValueError(f"{name}: arm length or cell budget exceeded")
    verify_fields(record, scores(tips), name)
    return tips


def remote_runs(directory=BATCHES):
    """Yield (seed, radius_um, tau_s, tips_um) in sorted order after all 24 pass."""
    from check_holdout import version
    if version() != VERSION:
        raise ValueError("Local BDF dependency fingerprint mismatch")
    verified = {}
    for source, seeds in SOURCES.items():
        folder = Path(directory) / source
        for case, record in records(folder, seeds).items():
            verified[case] = read_case(folder, case, record)
    for case, tips in sorted(verified.items()):
        seed, radius, tau = case
        yield seed, radius, tau, tips


def compare_copy(duplicate, tips):
    """Compare a duplicate numerically. Never produce an additional case."""
    if duplicate.shape != tips.shape or not np.isfinite(duplicate).all():
        raise ValueError("invalid duplicate trajectory")
    return float(np.max(np.abs(tips-duplicate))), scores(duplicate) == scores(tips)


def amber_cases(folder):
    """Validate Amber's alternate manifest format before comparing with Ben Gram."""
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8-sig"))
    verify_fields(manifest, dict(commit=COMMIT, tag="v0.8.0", bundle_sha256=BUNDLE,
        check_holdout_version=VERSION,
        check_holdout_sha256=sha((ROOT/"tools/check_holdout.py").read_bytes().replace(b"\r\n",b"\n")),
        runner_sha256=sha((folder/"run_hierarchy_bdf.py").read_bytes())), folder)
    verify_fields(manifest["parameters"],dict(dose_uM=DOSE,ratio=RATIO,
        fast_jacobian=True,n_cells=8,dt_s=5,duration_s=1800,save_interval_s=5),folder)
    pins = dict(line.split("==") for line in (ROOT/"requirements.txt").read_text().splitlines() if line)
    env = manifest["environment"]
    if env["packages"]!=pins or not env["python"].startswith("3.11."):
        raise ValueError(f"{folder}: environment mismatch")
    copies = {}
    for row in manifest["cases"]:
        case = row["seed"],row["radius_um"],row["tau_s"]
        if case in copies:
            raise ValueError(f"{folder}: duplicate case")
        record = dict(filename=row["file"],seed=case[0],radius=case[1],tau=case[2],
                      dose=DOSE,ratio=RATIO,bytes=row["size_bytes"],sha256=row["sha256"],
                      late_contact_sum=row["late_contact_sum"],late_mean=row["late_mean_cells"],
                      peak=row["peak_cells"])
        copies[case] = read_case(folder,case,record)
    if set(copies)!=set(product((421,422),RADII,TAUS)):
        raise ValueError(f"{folder}: incomplete or unexpected cases")
    return copies


def main():
    rows, differences = [], []
    amber = amber_cases(BATCHES/"amber")
    for seed, radius, tau, tips in remote_runs():
        case = seed, radius, tau
        source = next(s for s, seeds in SOURCES.items() if seed in seeds)
        if case in amber:
            differences.append(compare_copy(amber[case],tips))
        rows.append(dict(seed=seed, radius_um=radius, tau_s=tau, **scores(tips),
                         path=f"{source}/{filename(case)}",
                         amber_max_error_um=differences[-1][0] if case in amber else "",
                         amber_scores_match=int(differences[-1][1]) if case in amber else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "remote.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows)} BDF holdouts")
    if differences:
        print(f"{len(differences)} cross-machine repeats, maximum absolute coordinate "
              f"difference {max(x[0] for x in differences):.9g} um, "
              f"{sum(x[1] for x in differences)} matching scores")
    for seed, tau in product((421, 422, 423, 424), TAUS):
        group = [r for r in rows if (r["seed"], r["tau_s"]) == (seed, tau)]
        print(seed, tau, "mean late", np.mean([r["late_mean"] for r in group]),
              "mean peak", np.mean([r["peak"] for r in group]))


if __name__ == "__main__":
    main()

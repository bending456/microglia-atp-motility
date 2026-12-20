"""Post hoc full observer sensitivity to isotropic position errors.

Run 'python -B tools/priority60_tracking.py' from model/. Reads the frozen
40 um focal traces. Each preparation retains its own motion and morphology.
Simulated camera errors modify only the analysis of the existing trajectories.
"""
from pathlib import Path
import csv
import os
from time import perf_counter

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "results" / "mechanism"
OUT = SRC.parent / "priority60" / "tracking"
DOSES = (1000, 3000, 10000)
GROUPS = tuple(range(245, 253))
SIGMAS = (0., .05, .10, .20)
REPS = 256
BLOCK = 32
SEED = 772561
RULES = ("arrival", "movie")
METRICS = ("path", "active", "slow", "responders", "minutes", "hit")
TAGS = {2019: ("a", "m"), 2024: ("b", "n")}
PROFILES = {2019: ("rise11", "drive21", "recruit20", "constant2", "pause10"),
            2024: ("pause11", "spare11", "slow10", "sensing22", "desens11", "constant0", "pause10")}
TARGETS = {2019: np.array([1.50, 2.70, 5.30]), 2024: np.array([1.54, 1.22, .97])}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def observe(x, y, year):
    # x,y have dimensions repeat x sampled frame x cell x tip.
    # The source stays at the known origin. Errors on frame i are reused
    # in both the incoming and the outgoing displacement.
    m = x.shape[1] - 1
    dt = .5 if year == 2019 else 1/3  # minutes
    r2 = x*x+y*y
    hit = r2 <= 4
    seen = hit.any(1)
    first = np.where(seen, hit.argmax(1), m)
    dx = np.diff(x, axis=1)
    dy = np.diff(y, axis=1)
    rate = np.sqrt(dx*dx + dy*dy)/dt
    active = rate > .5
    t = np.arange(m)[None, :, None, None]
    results = []
    masks = []
    for rule in RULES:
        n = first if rule == "arrival" else np.full_like(first, m)
        end2 = np.take_along_axis(r2, n[:, None], axis=1)[:, 0]
        keep = (r2[:, 0] > 4) & (n > 0) & (r2[:, 0] > end2)
        if year == 2019:
            denom = keep.sum((1, 2), keepdims=True)
            assert np.all(denom >= 3)
            weight = keep / denom
        else:
            count = keep.sum(2, keepdims=True)
            keep &= count >= 3
            good = (count >= 3).sum(1, keepdims=True)
            assert np.all(good > 0)
            weight = keep / np.maximum(1, count) / good
        np.testing.assert_allclose(weight.sum((1, 2)), 1., atol=1e-13)
        valid = t < n[:, None]
        enabled = active & valid
        interval_weight = weight / np.maximum(1, n)
        path = (interval_weight*(rate*valid).sum(1)).sum((1, 2))
        frac = (interval_weight*enabled.sum(1)).sum((1, 2))
        assert np.all(frac > 0)
        fast = (interval_weight*(rate*enabled).sum(1)).sum((1, 2)) / frac
        elapsed = (weight*n).sum((1, 2))*dt
        touched = (weight*seen).sum((1, 2))
        results.append(np.column_stack([path, fast, 1-frac, keep.sum((1, 2)), elapsed, touched]))
        masks.append(keep)
    return np.stack(results, axis=1), np.stack(masks, axis=1), first, seen


def direct_check(xy, year):
    # Separate unvectorized reference for noisy and noise-free examples.
    dt = .5 if year == 2019 else 1/3
    result = []
    for rule in RULES:
        cells = []
        for c in range(8):
            tips = []
            for j in range(6):
                pos = xy[:, c, j]
                r = np.linalg.norm(pos, axis=1)
                contacts = np.flatnonzero(r <= 2.)
                n = contacts[0] if rule == "arrival" and contacts.size else len(r)-1
                if r[0] <= 2. or r[0] <= r[n] or not n:
                    continue
                v = np.linalg.norm(np.diff(pos[:n+1], axis=0), axis=1)/dt
                on = v > .5
                tips.append([v.mean(), v[on].sum()/n, on.mean(), n*dt, float(contacts.size > 0)])
            if year == 2019 or len(tips) >= 3:
                cells.append(tips)
        count = sum(len(q) for q in cells)
        val = (np.vstack(cells) if year == 2019 else np.array([np.mean(q, axis=0) for q in cells]))
        path, moving, frac, minutes, hit = val.mean(0)
        result.append([path, moving/frac, 1-frac, count, minutes, hit])
    return np.array(result)


def reobserve(year, g, dose, xy, legacy):
    # The standardised error is shared between settings and sigma levels.
    # Independent across doses, groups, studies, frames, coordinates and tips.
    r = np.random.Generator(np.random.PCG64([SEED, year, g, dose]))
    stride, end = (6, 240) if year == 2019 else (4, 360)
    assert xy.shape == (361, 8, 6, 2)
    pts = xy[:end+1:stride]
    x = np.ascontiguousarray(pts[..., 0][None])
    y = np.ascontiguousarray(pts[..., 1][None])
    ref, initial, first0, hit0 = observe(x, y, year)
    check = [[float(legacy[f"{tag}_{'pred' if k=='path' else k}"]) for k in METRICS] for tag in TAGS[year]]
    np.testing.assert_allclose(ref[0], check, atol=1e-10, rtol=1e-11)
    out = np.zeros((len(SIGMAS), REPS, 2, len(METRICS)+2))
    out[0, :, :, :len(METRICS)] = ref
    for start in range(0, REPS, BLOCK):
        z = r.standard_normal((BLOCK, 2, *x.shape[1:]))
        for i, sigma in enumerate(SIGMAS[1:], start=1):
            a = x+sigma*z[:, 0]
            b = y+sigma*z[:, 1]
            obs, masks, first, hit = observe(a, b, year)
            if g == GROUPS[0] and start == 0 and i == 2:
                reference = direct_check(np.stack([a[0],b[0]],axis=-1),year)
                np.testing.assert_allclose(obs[0],reference,atol=1e-11,rtol=1e-11)
            block = out[i, start:start+BLOCK]
            block[:, :, :len(METRICS)] = obs
            block[:, :, -2] = (masks != initial).sum((2, 3))
            # Distinguish final-frame contact from no contact, even when n is equal.
            block[:, :, -1] = ((first != first0) | (hit != hit0)).sum((1, 2))[:, None]
    assert np.isfinite(out).all()
    return out


def summarize(v, metric):
    se = v.std(ddof=1)/np.sqrt(REPS)
    return {metric: v.mean(), metric+"_mcse": se, metric+"_half_gap": v[:REPS//2].mean()-v[REPS//2:].mean()}


def run():
    assert REPS % BLOCK == 0
    refs = {(int(row["study"]), row["key"]): row for row in read(SRC/"comparison.csv")}
    metric_names = METRICS + ("changed_responders", "changed_first_hit")
    dose_rows, fit_rows, diffs = [], [], {}
    begin = perf_counter()
    for year, keys in PROFILES.items():
        for key in keys:
            profile = []
            for g in GROUPS:
                base = SRC/"distance"/f"{key}_{g}"
                archive = {int(q["dose"]): q for q in read(base.with_suffix('.csv')) if int(q["radius"]) == 40}
                with np.load(base.with_suffix('.npz'), allow_pickle=False) as data:
                    assert data["name"].item() == key and int(data["group"]) == g
                    profile.append([reobserve(year, g, d, data[f"t{d}_40"], archive[d]) for d in DOSES])
            values = np.mean(profile, axis=0)  # dose x sigma x repeat x rule x metric
            for i, sigma in enumerate(SIGMAS):
                for k, rule in enumerate(RULES):
                    header = dict(study=year, key=key, endpoint=rule, sigma_um=sigma)
                    v = values[:, i, :, k]
                    for j, dose in enumerate(DOSES):
                        row = dict(**header, dose_uM=dose, article_um_min=TARGETS[year][j])
                        for m, name in enumerate(metric_names):
                            row.update(summarize(v[j, :, m], name))
                        dose_rows.append(row)
                    mae = np.abs(v[:, :, 0].mean(1)-TARGETS[year]).mean()
                    if i == 0:
                        ref = refs[year, key]["mae" if k == 0 else "movie_mae"]
                        np.testing.assert_allclose(mae,float(ref),atol=1.e-10,rtol=0)
                    diff = v[-1]-v[0]
                    diffs[key,rule,i] = diff
                    row = dict(**header,mae_um_min=mae)
                    for j,dose in enumerate((1,3,10)):
                        row[f"v{dose}"] = v[j,:,0].mean()
                    for m,name in enumerate(METRICS[:3]):
                        row.update(summarize(diff[:,m], "delta_"+name))
                    fit_rows.append(row)
            print(year, key, f"elapsed {perf_counter()-begin:.1f} s", flush=True)
    contrast = []
    for k, rule in enumerate(RULES):
        for i, sigma in enumerate(SIGMAS):
            d = diffs["pause11",rule,i] - diffs["spare11",rule,i]
            row = dict(study=2024, endpoint=rule, sigma_um=sigma)
            for m,name in enumerate(METRICS[:3]):
                row.update(summarize(d[:,m],"delta_"+name+"_pause_minus_spare"))
            contrast.append(row)
    save("by_dose", dose_rows)
    save("scores", fit_rows)
    save("contrast", contrast)
    print("Max MC SE for mean observed speed", max(v["path_mcse"] for v in dose_rows))
    print("Max MC SE for active-speed difference in changes", max(v["delta_active_pause_minus_spare_mcse"] for v in contrast))
    print("Max MC SE for low-motion difference in changes", max(v["delta_slow_pause_minus_spare_mcse"] for v in contrast))
    print("Validated all zero-noise archive fields and paired sample calculations.")


if __name__ == "__main__":
    run()


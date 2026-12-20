"""Opt-in P2Y12 rate perturbations and offline checks for the turnover study."""
import csv
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.linalg import expm

from run_receptor import tip_speed_params
from migration_model import build_p2y12, load_default
from tip_screen import _transition


RATES = {
    "reference": {},
    "adapted": dict(koff=4., koff_d=.4, des=.003, des_r=.0003),
    "fast": dict(des=.03, des_r=.003),
    "affinity": dict(koff=4., koff_d=.4),
    "slow": dict(des=.003, des_r=.0003),
    "recovery": dict(rec=.012, rec_rev=.00004),
    "sensitive": dict(koff=.25, koff_d=.025),
}


def params(name):
    """Build a fresh migration parameter set. Overrides here are in s^-1."""
    return tip_speed_params(**RATES[name])


OUT = Path(__file__).resolve().parents[1] / "results" / "turnover"
DOSES = np.array([0., .001, .01, .1, .5, 1., 10., 63.77, 100., 310., 1000., 3100., 5100., 10000.])


def cycle(q):
    """Stationary cycle bias from directed rates. Undefined at zero ligand."""
    i, j = np.arange(4), np.array([1, 2, 3, 0])
    if np.prod(q[j, i]) == 0.:
        return None
    return np.prod(q[i, j])/np.prod(q[j, i])


def markov(name):
    """Check the production four-state generator and transition matrices."""
    mp = params(name)
    ch = build_p2y12(mp)
    if ch.states != ["R", "RA", "RAd", "Rd"]:
        raise ValueError("Unexpected P2Y12 state order")
    # Same batched propagator as the accelerated lookup table, at exact doses.
    fast = _transition(ch, DOSES, .5)
    for dose, half in zip(DOSES, fast, strict=True):
        molar = 1e-6*dose
        q = ch.Q(molar)
        pi = ch.steady_state(molar)
        if np.any(q[~np.eye(4, dtype=bool)] < 0.) or np.any(q.diagonal() >= 0.):
            raise ArithmeticError("Invalid transition rate")
        np.testing.assert_allclose(q.sum(1), 0., atol=1e-10)
        np.testing.assert_allclose(pi.sum(), 1., atol=1e-12, rtol=0.)
        np.testing.assert_allclose(pi @ q, 0., atol=1e-10)
        if pi.min() < -1e-12 or pi.max() > 1.+1e-12:
            raise ArithmeticError("Invalid stationary probabilities")
        flux = pi[:, None]*q
        current = (flux - flux.T)[np.arange(4), [1, 2, 3, 0]]
        np.testing.assert_allclose(current, current[0], atol=1e-10, rtol=0.)
        ratio = cycle(q)
        if dose == 0.:
            if ratio is not None:
                raise ArithmeticError("A zero-dose cycle has missing edges")
            np.testing.assert_allclose(current, 0., atol=1e-12)
        else:
            np.testing.assert_allclose(ratio, 300., rtol=1e-12, atol=0.)
            if current.mean() <= 0.:
                raise ArithmeticError("Unexpected circulation direction")

        short, full = expm(.5*q), expm(5.*q)
        ten = np.linalg.matrix_power(half, 10)
        matrices = np.stack([short, full, half, ten])
        if matrices.min() < -1e-9 or matrices.max() > 1.+1e-9:
            raise ArithmeticError("Nonstochastic transition matrix")
        np.testing.assert_allclose(matrices.sum(2), 1., rtol=0., atol=1e-9)
        np.testing.assert_allclose(ten, full, atol=1e-9, rtol=0.)
        yield dict(preset=name, agonist_uM=dose, cycle_ratio=ratio,
                   current_s=current.mean(), max_current_difference=np.ptp(current),
                   max_generator_row_error=abs(q.sum(1)).max(),
                   min_stationary=pi.min(), stationary_residual=abs(pi @ q).max(),
                   R=pi[0], RA=pi[1], RAd=pi[2], Rd=pi[3],
                   min_transition=matrices.min(), max_transition=matrices.max(),
                   max_transition_row_error=abs(matrices.sum(2)-1.).max(),
                   exact_semigroup_error=abs(np.linalg.matrix_power(short, 10)-full).max(),
                   fast_5s_error=abs(ten-full).max())


def pulse(name, dose):
    """Two identical ADP exposures drive the unmodified coupled migration RHS."""
    cell = load_default(params(name))
    y = cell.y_rest.copy()
    p = y[cell.sl12f].copy()
    for i, (duration, ligand) in enumerate(((60., dose), (120., 0.))*2):
        segment = dict(ATP=0., ADP=ligand, dur=duration, grad=0., clamp=True)
        t, state, out = cell.simulate_mig([segment], y0=y, max_step=2.)
        y = state[-1]
        p = p @ expm(duration*cell.m12.Q(1e-6*ligand))
        x = state[:, cell.sl12f]
        np.testing.assert_allclose(x, state[:, cell.sl12b], atol=1e-8, rtol=0.)
        np.testing.assert_allclose(x[-1], p, atol=5e-5, rtol=0.)
        np.testing.assert_allclose(x.sum(1), 1., atol=5e-5, rtol=0.)
        if not np.isfinite(state).all() or x.min() < -1e-7 or x.max() > 1.0000001:
            raise ArithmeticError("Invalid coupled state")
        for key in ("Gi", "PIP3"):
            if out[key].min() < -1e-7 or out[key].max() > 1.0000001:
                raise ArithmeticError(f"{key} outside physical range")
        yield dict(preset=name, pulse_ADP_uM=dose, phase=("dose", "wash")[i%2],
                   repetition=i//2+1, duration_s=t[-1], RA_peak=x[:, 1].max(),
                   RA_end=x[-1, 1], available_end=x[-1, :2].sum(),
                   Gi_peak=out["Gi"].max(), Gi_end=out["Gi"][-1],
                   PIP3_end=out["PIP3"][-1], calcium_peak_nM=1e3*out["Ca"].max(),
                   max_state_error_vs_expm=abs(x[-1]-p).max(),
                   sum_error=abs(x.sum(1)-1.).max(), min_probability=x.min())


def calcium(name):
    """Replay the archived Ca-free human-cell comparison for each receptor preset."""
    from validate_calcium import WT, halfmax
    doses, means = WT[:, 0], WT[:, 1]
    target = means/means[-1]
    cell = load_default(params(name), ext_ca=0.)
    peaks = []
    for dose in doses:
        t, _, out = cell.simulate_mig([dict(dur=60., ATP=0., ADP=dose)],
                                      max_step=.1, pre_equilibrate=75.)
        ca = 1e3*out["Ca"]
        sampled = np.interp(np.arange(0., 60.01, 3.), t, ca)
        peaks.append([ca.max()-ca[0], sampled.max()-sampled[0]])
    for sampling, signal in zip(("adaptive", "3s"), np.array(peaks).T, strict=True):
        response = signal/signal[-1]
        error = response-target
        fit, interp = halfmax(doses, response)
        for i, dose in enumerate(doses):
            yield dict(preset=name, sampling=sampling, ADP_uM=dose, peak_rise_nM=signal[i],
                       normalized=response[i], WT_normalized=target[i], difference=error[i],
                       hill_fit_uM=fit, half_interpolated_uM=interp, rmse=np.sqrt(np.mean(error**2)))


def summarize(name, checks, pulses, curve):
    mp = params(name)
    at_one = next(row for row in checks if row["agonist_uM"] == 1.)
    first, wash, second, _ = (r for r in pulses if r["pulse_ADP_uM"] == 1.)
    return dict(preset=name, koff=mp.koff, koff_d=mp.koff_d, des=mp.des, des_r=mp.des_r,
                rec=mp.rec, rec_rev=mp.rec_rev, kd_uM=1e6*mp.koff/mp.kon,
                kd_desensitized_uM=1e6*mp.koff_d/mp.kon_d,
                cycle_ratio=at_one["cycle_ratio"], current_1uM_s=at_one["current_s"],
                stationary_RA_1uM=at_one["RA"], RA_60s=first["RA_end"],
                available_after_wash=wash["available_end"],
                Gi_peak_1=first["Gi_peak"], Gi_peak_2=second["Gi_peak"],
                Gi_peak_ratio=second["Gi_peak"]/first["Gi_peak"],
                calcium_fit_uM=curve[0]["hill_fit_uM"], calcium_rmse=curve[0]["rmse"],
                calcium_fit_3s_uM=curve[-1]["hill_fit_uM"], calcium_rmse_3s=curve[-1]["rmse"])


def save(filename, rows):
    with (OUT/filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            if not all(np.isfinite(x) for x in row.values() if isinstance(x, (int, float))):
                raise ArithmeticError(f"Nonfinite values in {filename}")
            writer.writerow(row)


def main():
    summary, rates, repeat, curves = [], [], [], []
    for name in RATES:
        check = list(markov(name))
        pulses = [row for dose in (1., 63.77) for row in pulse(name, dose)]
        curve = list(calcium(name))
        summary.append(summarize(name, check, pulses, curve))
        rates.extend(check)
        repeat.extend(pulses)
        curves.extend(curve)
        print(name, "Ca midpoint (µM)", curve[0]["hill_fit_uM"], flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    save("rates.csv", summary)
    save("rates_markov.csv", rates)
    save("rates_pulses.csv", repeat)
    save("rates_calcium.csv", curves)


if __name__ == "__main__":
    main()

"""Reproduce current and calcium comparisons in results/validation/calcium.

Run with python -B tools/validate_calcium.py from the model directory.
Uses frozen v0.6.0 parameters. Curve fitting estimates curve summaries only.
Experiment provenance, matching assumptions and limitations are in README.md.
"""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.linalg import expm
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "p2x_markov"), str(ROOT / "migration")]
import calibrate
import calibrate_ca
from migration_model import calibrated_params, load_default
from ca_cascade import MicrogliaCa
from p2x_markov import current


def write(folder, filename, rows):
    with (folder / filename).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            for v in row.values():
                if isinstance(v, (float, np.floating)) and not np.isfinite(v):
                    raise ArithmeticError((filename, row))
            w.writerow({k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})


def provenance(folder):
    paths = ["p2x_markov/" + f for f in ("calibrate.py", "calibrate_ca.py", "ca_cascade.py",
                                         "p2x_markov.py", "ca_params.json", "fitted_params.json")]
    for p in paths[2:]:
        vendor = p.replace("p2x_markov/", "migration/vendor/")
        if (ROOT / p).read_bytes() != (ROOT / vendor).read_bytes():
            raise RuntimeError("Vendor mismatch for " + p)
    paths.extend(["migration/migration_model.py", "migration/sensing_fit.json"])
    write(folder, "inputs.csv", [dict(path=p, sha256=hashlib.sha256((ROOT / p).read_bytes()).hexdigest())
                                 for p in paths])


def internal(folder, cell):
    rows = []
    for layer, (pred, anchor), targets in [
        ("P2X4", calibrate.p2x4_features(cell.m4.params), calibrate.P2X4_TARGETS),
        ("P2X7", calibrate.p2x7_features(cell.m7.params), calibrate.P2X7_TARGETS),
        ("Ca", (calibrate_ca.features(cell.cp, cell.m4, cell.m7), None), calibrate_ca.TARGETS),
    ]:
        for name, (goal, scale, note) in targets.items():
            status = {"peak10_over_peak100": "secondary literature ratio",
                      "growth_30s_over_2s_1mM": "qualitative growth encoded numerically",
                      "osc_100uM": "shape constraint", "osc_10uM": "shape constraint"
                      }.get(name, "placeholder")
            rows.append(dict(layer=layer, feature=name, basis=status, target=goal,
                             model=pred[name], weight_scale=scale, scaled_error=(pred[name]-goal)/scale,
                             calibration_note=note))
        if anchor is not None:
            rows.append(dict(layer=layer, feature="current_pA", basis="amplitude scaling",
                             target=-375 if layer == "P2X4" else -100, model=anchor,
                             weight_scale="", scaled_error="", calibration_note="calibrate.py"))
    write(folder, "internal.csv", rows)


def comparison(rows, paper, panel, endpoint, evidence, units, reference, model,
               *, relation="estimate", variant="integrated"):
    err = model - reference if relation in ("estimate", "approximate") else ""
    ratio = model/reference if err != "" and reference > 0 else ""
    rows.append(dict(paper=paper, panel=panel, endpoint=endpoint, evidence=evidence,
                     variant=variant, units=units, relation=relation, reference=reference,
                     model=model, difference=err, fold=ratio))


def halfmax(x, y):
    """Summarize a dose curve independently of the frozen biological model."""
    def hill(x, bottom, top, center, slope):
        return bottom + (top-bottom) / (1+(center/x)**slope)
    x = np.asarray(x)
    y = np.asarray(y) / np.max(y)
    fit, _ = curve_fit(hill, x, y, p0=[0., 1., np.median(x), 1.],
                       bounds=([-1, 0, 1e-12, .01], [1, 3, x[-1]*10, 20]), maxfev=3000)
    if y[0] > .5 or y[-1] < .5:
        raise ValueError("Half-max not bracketed")
    k = np.nonzero(y >= .5)[0][0]
    interpolated = np.exp(np.interp(.5, y[k-1:k+1], np.log(x[k-1:k+1])))
    return fit[2], interpolated


def pulse(cell, dose, duration, voltage, state=None):
    # Uniform 1 ms near onset, 10 ms thereafter. Current magnitudes in pA.
    currents, end = [], []
    for m, p in zip((cell.m4, cell.m7), state or (None, None)):
        t, P = m.simulate([(1., dose*1e-6, .001), (duration-1., dose*1e-6, .01)], p0=p)
        if not np.allclose(P.sum(axis=1), 1., atol=1e-7, rtol=0):
            raise ValueError("Mass balance failure")
        currents.append(-current(m, P, V=voltage))
        end.append(P[-1])
    return t, currents[0], currents[1], end


def wash(cell, state, duration):
    return [p @ expm(m.Q(0.) * duration) for p, m in zip(state, (cell.m4, cell.m7))]


def toulme(cell, folder, rows):
    doses = np.logspace(-1, 3, 41)
    peak = [pulse(cell, dose, 2., -60.)[1].max() for dose in doses]
    ec, interp = halfmax(doses, peak)
    for estimator, value in (("4PL", ec), ("interpolation", interp)):
        comparison(rows, "Toulme 2010", "7B", "ATP EC50", "same study as fit",
                   "uM", 33., value, variant="P2X4 " + estimator)
    write(folder, "toulme_dose.csv", [dict(ATP_uM=d, P2X4_peak_pA=i)
                                      for d, i in zip(doses, peak)])


def janks(cell, folder, rows):
    doses = np.logspace(-2, 2, 41)  # mM, independent 3 s challenges
    peaks = []
    for dose in doses:
        _, i4, i7, _ = pulse(cell, 1000*dose, 3., -60.)
        peaks.append(dict(ATP_mM=dose, P2X4_peak_pA=i4.max(), P2X7_peak_pA=i7.max(),
                          total_peak_pA=(i4+i7).max()))
    write(folder, "janks_dose.csv", peaks)
    ec, interp = halfmax(doses, [r["P2X7_peak_pA"] for r in peaks])
    for estimator, value in (("4PL", ec), ("interpolation", interp)):
        comparison(rows, "Janks 2018", "2d", "ATP EC50", "catalog external",
                   "mM", 4.7, value, variant="P2X7 " + estimator)
    comparison(rows, "Janks 2018", "2", "100 uM ATP peak", "catalog external", "pA",
               "", peaks[10]["total_peak_pA"], relation="undetected", variant="P2X4+P2X7")
    pulses = []
    for wash_s in (12, 15):
        m = cell.m7
        p = m.steady_state(0.)
        on, off = expm(m.Q(.01)*3), expm(m.Q(0.)*wash_s)
        for n in range(1, 61):
            baseline = -current(m, p)
            p = p @ on
            amplitude = -current(m, p)
            if n == 1:
                first = amplitude
            pulses.append(dict(wash_s=wash_s, pulse=n, baseline_pA=baseline,
                               end_pA=amplitude, end_over_first=amplitude/first))
            p = p @ off
        comparison(rows, "Janks 2018", "3a-b", "10 mM ATP pulse 60/1", "catalog external",
                   "fold", 4., amplitude/first, relation="approximate",
                   variant=f"P2X7 wash {wash_s}s")
    write(folder, "janks_pulses.csv", pulses)


def rifat(cell, rows):
    for dose, finding in [(200, "undetected"), (5000, "sustained inward")]:
        _, i4, i7, _ = pulse(cell, dose, 30., -30.)
        for variant, y in [("P2X4+P2X7", i4+i7), ("P2X7", i7)]:
            comparison(rows, "Rifat 2024", "S2G" if dose == 200 else "2F",
                       f"{dose} uM ATP " + ("peak" if dose == 200 else "30 s"),
                       "catalog direction", "pA", "", y.max() if dose == 200 else y[-1],
                       relation=finding, variant=variant)


def visentin(cell, folder, rows):
    currents = []
    q = {}
    for dose, target in ((100, 75), (3000, 40)):
        t, i4, i7, end = pulse(cell, dose, 30, -70.)
        y = i4 + i7
        pk = y.max()
        q[dose] = (pk, np.max(y[t < 2.00001]))
        des = 100*(1-y[-1]/pk)
        comparison(rows, "Visentin 1999", "4", f"desensitization {dose} uM ATP",
                   "external dose band", "%", target, des, relation="approximate",
                   variant="P2X4+P2X7")
        for i in range(0, len(t), 5):
            currents.append(dict(ATP_uM=dose, time_s=t[i], I4_pA=i4[i], I7_pA=i7[i],
                                 total_pA=y[i]))
        if dose == 100:
            k = np.argmax(y)
            # Fit a single exponential on a uniformly sampled postpeak trace.
            x = np.arange(t[k], t[-1], .01)
            def decay(x, a, tau, b):
                return a*np.exp(-x/tau)+b
            pars, _ = curve_fit(decay, x-x[0], np.interp(x, t, y), p0=[pk, 5., 0.])
            comparison(rows, "Visentin 1999", "4", "decay tau at 100 uM ATP", "external dose band",
                       "s", 5., pars[1], relation="approximate", variant="P2X4+P2X7")
            _, j4, j7, _ = pulse(cell, dose, 30, -70., wash(cell, end, 120))
            second = (j4+j7).max()
            for metric, value in [("peak2/peak1", second/pk),
                                  ("recovered fraction", (second-y[-1])/(pk-y[-1]))]:
                comparison(rows, "Visentin 1999", "6", "100 uM ATP " + metric,
                           "external subgroup", "%", 20., value*100,
                           relation="upper bound", variant="P2X4+P2X7")
    for i, window in enumerate((30, 2)):
        comparison(rows, "Visentin 1999", "1,3", "3 mM / 100 uM ATP peak",
                   "external", "fold", 550/65, q[3000][i]/q[100][i],
                   variant=f"P2X4+P2X7 peak in {window}s")
    write(folder, "visentin_current.csv", currents)


def trang(cell, folder, rows):
    data = []
    for gap in (60, 57):
        state = None
        for n in range(1, 5):
            for dose in (10, 300):
                t, i4, i7, end = pulse(cell, dose, 3, -40., state)
                y = i4 + i7
                i400 = np.interp(.4, t, y)
                i1 = y.max() if y[-1] < i400 else i400
                data.append(dict(wash_s=gap, pair=n, ATP_uM=dose, peak_pA=y.max(),
                                 I400ms_pA=i400, I3s_pA=y[-1], I1_pA=i1,
                                 end_over_400ms=y[-1]/i400, peak_s=t[np.argmax(y)]))
                state = wash(cell, end, gap)
        for dose, ref in ((10, -.25), (300, -.11)):
            y = np.array([r["I1_pA"] for r in data if r["wash_s"] == gap and r["ATP_uM"] == dose])
            slope = np.polyfit(np.arange(1, 5), y/y[0], 1)[0]
            comparison(rows, "Trang 2020", "5I", f"{dose} uM normalized current slope",
                       "catalog proxy", "per pair", ref, slope, variant=f"P2X4+P2X7 wash {gap}s")
    write(folder, "trang_alternating.csv", data)


def calcium(folder, rows):
    summaries, traces, kinetics = [], [], []
    for kind in ("integrated", "standalone"):
        for bath, pre in ((1, 0), (0, 30), (0, 600)):
            c = load_default(calibrated_params(), ext_ca=float(bath))
            if kind == "integrated":
                t, Y, f = c.simulate_mig([dict(dur=60, ATP=100, ADP=0)], max_step=.05,
                                         pre_equilibrate=pre)
            else:
                c = MicrogliaCa(c.m4, c.m7, cp=c.cp)
                t, Y, f = c.simulate([(60, 100e-6)], max_step=.05, pre_equilibrate=pre)
            ca = 1000*f["Ca"]
            grid = np.arange(0, 60.01, .25)
            for s, y in zip(grid, np.interp(grid, t, ca)):
                traces.append(dict(variant=kind, bath=bath, pre_s=pre, time_s=s, calcium_nM=y))
            peak = np.max(ca[t <= 30])
            delta = ca.max()-ca[0]
            if bath:
                ref = delta
                for label, value, target in (("2 s level", np.interp(2., t, ca), 490.),
                                             ("peak change", peak-ca[0], 940.),
                                             ("peak level", peak, 940.)):
                    comparison(rows, "Toulme 2012", "7, Table 3", "100 uM ATP " + label,
                               "catalog transfer", "nM", target, value, variant=kind)
            if pre == 30:
                comparison(rows, "Toulme 2012", "Table 3", "Ca-free 100 uM ATP peak change",
                           "catalog transfer", "nM", 15., peak-ca[0], variant=kind)
            if pre == 600:
                comparison(rows, "Palomba 2021", "1, Table 1", "Ca-free / control delta peak",
                           "catalog proxy", "fraction", .014/.142, delta/ref, variant=kind)
            if pre != 30 and kind == "integrated":
                # T0-100 can exceed the 60 s application. Include the wash.
                tw, _, obs = c.simulate_mig([dict(dur=720, ATP=0, ADP=0)], y0=Y[-1], max_step=.5)
                times = np.r_[t, 60 + tw[1:]]
                response = np.r_[ca, 1000*obs["Ca"][1:]]
                for step in (0, 3):
                    ts = times if step == 0 else np.arange(0., 780.1, step)
                    y = np.interp(ts, times, response) - response[0]
                    k = y.argmax()
                    below = np.flatnonzero(y[k:] <= y[k]*.5)
                    half = ts[k + below[0]] - ts[k] if len(below) else ""
                    kinetics.append(dict(bath=bath, pre_s=pre, sampling_s=step, delta_nM=y[k],
                                         rise_s=ts[k], time_to_half_s=half))
                    label = "control" if bath else "Ca-free"
                    comparison(rows, "Palomba 2021", "Table 1", label + " rise",
                               "catalog proxy", "s", 114 if bath else 336, ts[k],
                               variant=f"integrated sampling {step}s")
                    if bath and half != "":
                        comparison(rows, "Palomba 2021", "Table 1", "control decay to 50%",
                                   "catalog proxy", "s", 419, half,
                                   variant=f"integrated sampling {step}s")
            summaries.append(dict(variant=kind, bath=bath, pre_s=pre, baseline_nM=ca[0],
                                  store_uM=Y[0, c.iER], level_2s_nM=np.interp(2., t, ca),
                                  peak_30s_nM=peak, time_peak_30s_s=t[np.argmax(ca[t <= 30])],
                                  delta_60s_nM=delta, ratio_delta_60s=delta/ref))
    write(folder, "calcium_steps.csv", summaries)
    write(folder, "calcium_traces.csv", traces)
    write(folder, "palomba_kinetics.csv", kinetics)
    pulses = []
    for dose in (10, 3000):
        c = load_default(calibrated_params())
        protocol = [dict(dur=30, ATP=dose, max_step=.05), dict(dur=150, ATP=0, max_step=.5)]
        t, Y, f = c.simulate_mig(protocol * 3)
        for i in range(3):
            w = (t >= 180*i) & (t <= 180*i+30)
            ca = f["Ca"][w]*1000
            change = ca.max() - ca[0]
            if i == 0:
                first = change
            pulses.append(dict(ATP_uM=dose, pulse=i+1, baseline_nM=ca[0], peak_nM=ca.max(),
                               delta_nM=change, end_fraction=(ca[-1]-ca[0])/change,
                               delta_over_first=change/first))
    write(folder, "visentin_calcium.csv", pulses)
    stores = []
    for block in (0., 1.):
        c = load_default(calibrated_params(), serca_block=block)
        t, Y, f = c.simulate_mig([dict(dur=30, ATP=10)], max_step=.05, pre_equilibrate=600)
        delta = 1000*(f["Ca"].max()-f["Ca"][0])
        stores.append(dict(SERCA_block=block, store_initial_uM=c.y_rest[c.iER],
                           store_at_600s_uM=Y[0, c.iER], baseline_nM=1000*f["Ca"][0],
                           delta_nM=delta))
    comparison(rows, "Visentin 1999", "10B", "10 uM ATP after 600 s SERCA block",
               "external direction", "nM", "", delta, relation="rise")
    write(folder, "visentin_stores.csv", stores)


# Jairaman et al. eLife 2022, Fig 2 source data 1, sheet 2, C,F,G,H11:19.
# C9 says mM, but the chart and 650 nM text EC50 imply uM. See README.
WT = np.array([
    [.001, .081121, .022144, 91],
    [.002, .037045, .007235, 192],
    [.010, .039630, .006630, 317],
    [.020, .233181, .025394, 283],
    [.1, .344550, .023095, 474],
    [1., .702047, .034686, 264],
    [5., 1.010528, .023666, 226],
    [10., 1.004666, .027117, 369],
    [100., 1.328487, .025575, 195],
])


def jairaman(folder, rows):
    wt_dose, wt_mean, wt_sem, n = WT.T
    test = wt_mean / wt_mean[-1]
    curve, metrics = [], []
    for pre in (75, 30):
        c = load_default(calibrated_params(), ext_ca=0.)
        peak, sample = [], []
        for dose in wt_dose:
            t, Y, f = c.simulate_mig([dict(dur=60, ADP=dose, ATP=0)], max_step=.1,
                                     pre_equilibrate=pre)
            y = f["Ca"]*1000
            peak.append(y.max()-y[0])
            sample.append(np.interp(np.arange(0., 60.01, 3.), t, y).max()-y[0])
        for sampling, signal in [("continuous", peak), ("3s", sample)]:
            pred = np.array(signal) / signal[-1]
            errors = pred-test
            for i, dose in enumerate(wt_dose):
                curve.append(dict(pre_s=pre, sampling=sampling, ADP_uM=dose,
                                  WT_mean_ratio=wt_mean[i], WT_sem=wt_sem[i], n=int(n[i]),
                                  delta_model_nM=signal[i], WT_normalized=test[i],
                                  model_normalized=pred[i], difference=errors[i]))
            ec, interp = halfmax(wt_dose, pred)
            metrics.append(dict(pre_s=pre, sampling=sampling, WT_fit_uM=halfmax(wt_dose, test)[0],
                                model_fit_uM=ec, model_half_max_uM=interp,
                                rmse=np.sqrt(np.mean(errors**2)), mae=np.abs(errors).mean(),
                                max_abs=np.abs(errors).max()))
            comparison(rows, "Jairaman 2022", "2C", "WT ADP EC50 Ca-free", "prior informed",
                       "uM", .650, ec, variant=f"integrated pre {pre}s {sampling}")
    write(folder, "jairaman_curve.csv", curve)
    write(folder, "jairaman_metrics.csv", metrics)


def plot(folder):
    """Redraw the figure using the tables without rerunning ODE integrations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def read(name, **filters):
        with (folder / (name + ".csv")).open(encoding="utf8") as f:
            return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filters.items())]

    def col(table, key):
        return np.array([float(r[key]) for r in table])

    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(11, 7.7))
    fig.subplots_adjust(top=.85, bottom=.125, left=.09, right=.975, wspace=.29, hspace=.55)
    ink, blue, gray, orange = "#172F45", "#006F7A", "#647A94", "#B74815"
    fig.text(.09, .95, "ATP currents and calcium responses", fontsize=18, weight="bold", color=ink)
    fig.text(.09, .907, "Frozen v0.6.0 predictions in teal    /    Experimental references in orange",
             fontsize=11, color=gray)
    for ax, title in zip((a, b, c, d), ("A   Human P2X7 dose sensitivity", "B   Human P2X7 facilitation",
                                         "C   C8-B4 calcium after 100 µM ATP", "D   Human WT calcium in Ca-free buffer")):
        ax.set_title(title, loc="left", color=ink, fontsize=12, weight="bold", pad=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#A7BAC9")
        ax.tick_params(colors=ink, labelsize=9)
        ax.grid(axis="y", color="#DFE7ED", linewidth=.8)
        ax.set_axisbelow(True)
    q = read("janks_dose")
    y = col(q, "P2X7_peak_pA")
    a.semilogx(col(q, "ATP_mM"), y/y.max(), color=blue, lw=2)
    r = read("comparisons", paper="Janks 2018", variant="P2X7 4PL")[0]
    for key, color, ypos in [("model", blue, .65), ("reference", orange, .31)]:
        x = float(r[key])
        a.plot(x, .5, "o", ms=7, color=color)
        a.text(x, ypos, f"{x:.2g} mM", ha="right" if key == "model" else "center",
               color=color, fontsize=10, weight="bold")
    a.set(xlabel="ATP (mM)", ylabel="Peak / maximum", ylim=(-.035, 1.08))
    r = read("janks_pulses", wash_s=12)
    b.plot(col(r, "pulse"), col(r, "end_over_first"), color=blue, lw=2)
    b.plot(60, 4, "o", color=orange, ms=7)
    b.text(57, 3.9, "Reported ≈4×", color=orange, ha="right", va="center")
    b.text(58, 1.87, "Model 1.63×", color=blue, ha="right")
    b.set(xlabel="10 mM ATP pulse number", ylabel="Current / first pulse", ylim=(.8, 4.35))
    for variant, color, label in [("integrated", blue, "Integrated"),
                                  ("standalone", gray, "Standalone")]:
        t = read("calcium_traces", variant=variant, bath=1)
        c.plot(col(t, "time_s"), col(t, "calcium_nM"), color=color, lw=2, label=label)
    c.errorbar(2, 490, yerr=15, fmt="o", color=orange, capsize=4, label="Measured at 2 s")
    c.set(xlabel="Time from onset (s)", ylabel="Cytosolic calcium (nM)", xlim=(0, 15), ylim=(0, 1200))
    c.legend(frameon=False, fontsize=9)
    q = read("jairaman_curve", pre_s=75, sampling="continuous")
    x = col(q, "ADP_uM")
    d.semilogx(x, col(q, "model_normalized"), "o-", ms=4, color=blue, lw=2, label="Integrated")
    d.errorbar(x, col(q, "WT_normalized"), yerr=col(q, "WT_sem")/float(q[-1]["WT_mean_ratio"]),
               fmt="o", color=orange, capsize=3, label="WT mean ± scaled SEM")
    d.set(xlabel="ADP (µM)", ylabel="Peak rise / rise at 100 µM", ylim=(-.05, 1.12))
    d.legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(.09, .025, "A–B   Janks 2018, Figs 2–3       C   Toulmé 2012, Fig 7       D   Jairaman 2022, Fig 2C"
             "   •   Prior-informed comparison", color=gray, fontsize=9)
    fig.savefig(folder / "calcium.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/validation/calcium")
    parser.add_argument("--replot", action="store_true", help="Redraw from existing CSVs only")
    args = parser.parse_args()
    folder = args.out
    if args.replot:
        return plot(folder)
    folder.mkdir(parents=True, exist_ok=True)
    provenance(folder)
    rows = []
    cell = load_default(calibrated_params())
    internal(folder, cell)
    toulme(cell, folder, rows)
    janks(cell, folder, rows)
    rifat(cell, rows)
    visentin(cell, folder, rows)
    trang(cell, folder, rows)
    calcium(folder, rows)
    jairaman(folder, rows)
    write(folder, "comparisons.csv", rows)
    print(f"Wrote {len(rows)} contrasts (including variants) to {folder}")


if __name__ == "__main__":
    main()

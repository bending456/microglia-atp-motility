"""Vectorized screening for the competitive, two-pole moving-tip model.

This integrates the same clamped point-source protocols as process_extension
at r0=40, a=1, lambda=200, L_tip=5, r_stop=2 (µm), with zero bath ATP.
At each movement step the receptor generators are constant. Propagate all
five Markov channels by scaled matrix exponentials and use explicit midpoint
substeps (at most 0.1 s) for the coupled calcium, Gi, LEGI and PIP3 dynamics.
Akt and MLC do not feed these equations or the tip velocity and are omitted.
Use the original BDF solver to verify candidates, especially near the cutoff.

Run python tools/tip_screen.py to compare against saved BDF endpoints.
"""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "migration"))
from migration_model import MigParams, load_default


def _transition(channel, ligand, seconds):
    """Batched exp(seconds * Q) for ligand in µM, using row probabilities."""
    z = (channel.Q0 + (ligand * 1e-6)[:, None, None] * channel.Q1) * seconds
    # Scale to an infinity norm <= 1/4 before a degree-12 Taylor polynomial.
    norm = np.abs(z).sum(axis=-1).max()
    k = int(np.ceil(np.log2(max(1., 4 * norm))))
    z /= 2**k
    eye = np.eye(z.shape[-1])
    m = eye
    for i in range(12, 0, -1):
        m = eye + z @ m / i
    for _ in range(k):
        m = m @ m
    return m


def _rhs(cell, y, receptors, power, floor):
    """Reduced nonlinear state derivatives, one column per candidate."""
    p4, p7, py, pf, pb = receptors
    g, ip3, ca, er, inact, soce, gf, gb, inhibitor, front, back = y
    c, m = cell.cp, cell.mp
    ca = np.maximum(ca, 1e-6)
    gi = .5 * (gf + gb)
    gq = c.kG * py[:, cell.my.idx["RA"]] * c.w_p2y
    plc = c.v_plc * (g + m.w_gi_plc * gi) * ca / (ca + c.K_plc_ca)
    release = cell._ip3r(ip3, ca, er, inact) + c.v_erleak * (er - ca) - cell._serca(ca)
    j4, j7 = cell.p2x_ca_flux(p4, p7)
    q2 = c.d2 * (ip3 + c.d1) / (ip3 + c.d3)
    drive = m.k_pi3k * cell._fca(ca)
    loss = m.k_pten * (inhibitor + m.i0)

    def weighted_gi(p, signal):
        r = np.maximum(p[:, 0], 0.)
        ra = np.maximum(p[:, 1], 0.)
        q = ra / np.maximum(r + ra, 1e-9)
        return np.maximum(signal, 0.) * (floor + q**power)

    wf, wb = weighted_gi(pf, gf), weighted_gi(pb, gb)
    scale = (np.maximum(gf, 0.) + np.maximum(gb, 0.)) / np.where(wf + wb > 0., wf + wb, 1.)
    return np.array([
        gq * (1-g) - c.kGoff * g,
        plc - c.k_ip3 * (ip3 - c.IP3_rest),
        release + j4 + j7 + c.v_soce * soce + cell.J_pmleak - cell._pmca(ca),
        -release * c.beta_er / c.c1,
        c.a2 * (q2 * (1-inact) - ca * inact),
        (cell._s_inf(er) - soce) / c.tau_soce,
        m.kGi * pf[:, cell.i_RA] * (1-gf) - m.kGioff * gf,
        m.kGi * pb[:, cell.i_RA] * (1-gb) - m.kGioff * gb,
        (gi - inhibitor) / m.tau_I,
        drive * wf * scale * (1-front) - loss * front,
        drive * wb * scale * (1-back) - loss * back,
    ])


def batch(h, q0, source, *, f_adp=.30, dt=10., T=1800., varied=None):
    """Screen broadcastable h, q0, ATP source (µM) and ADP fraction arrays.

    dt and T are scalar seconds. Endpoints have the broadcast shape.
    arrival_s is the first sampled hit of 2 µm, NaN for misses. Mean
    speed is net advance divided by time through arrival or the horizon.
    Optional varied arrays share the broadcast shape. Only the listed
    kinetic rates and readouts can change without recomputing resting Ca.
    """
    arrays = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (h, q0, source, f_adp)))
    shape = arrays[0].shape
    h, q0, source, f_adp = (a.ravel() for a in arrays)
    if (not all(np.isfinite(a).all() for a in arrays) or np.any(h < 1)
            or np.any((q0 <= 0) | (q0 > 1)) or np.any(source < 0) or np.any(f_adp < 0)
            or not np.isfinite(dt) or dt <= 0 or not np.isfinite(T) or T < 0):
        raise ValueError("Expected finite h>=1, 0<q0<=1, nonnegative source, f_adp, T and dt>0")
    cell = load_default(MigParams(sensing="competitive"))
    m = cell.mp
    length = 5.
    if varied:
        def column(value):
            return np.broadcast_to(np.asarray(value, dtype=float), shape).ravel()

        for name,value in varied.items():
            data = column(value)
            if not (np.isfinite(data).all() and (data > 0.).all()):
                raise ValueError(name)
            if name in ("koff", "des"):
                # RA -> R or RA -> RAd. The ligand-free stationary
                # distribution puts zero mass on both occupied states.
                Q = cell.m12.Q0
                if Q.ndim == 2:
                    Q = cell.m12.Q0 = np.tile(Q, (h.size, 1, 1))
                dest = 0 if name == "koff" else 2
                Q[:,1,1] -= data - Q[:,1,dest]
                Q[:,1,dest] = data
            elif name == "L_tip":
                length = data
            elif name in ("kGi", "k_pi3k", "v_proc_max", "K_pol", "p_noise"):
                setattr(m, name, data)
            else:
                raise ValueError(name)
    floor = q0**h
    channels = (cell.m4, cell.m7, cell.my, cell.m12, cell.m12)
    slices = (cell.sl4, cell.sl7, cell.sly, cell.sl12f, cell.sl12b)
    p = [np.tile(cell.y_rest[sl], (h.size, 1)) for sl in slices]
    y = np.zeros((11, h.size))
    y[:6] = cell.y_rest[cell.iG:cell.Nca, None]
    r = np.full_like(h, 40.)
    arrival = np.full_like(h, np.nan)
    peak = np.zeros_like(h)
    last = np.zeros_like(h)
    t = 0.
    for k in range(1, int(np.ceil(T / dt)) + 1):
        moving = r > 2.
        if not moving.any():
            break
        end = min(k * dt, T)
        step = end - t
        if step <= 0:  # roundoff when T/dt is just above an integer
            break
        a = source / r * np.exp(-(r-1) / 200.)
        agonist = (f_adp + m.atp_rel) * a
        half_gradient = .5 * np.minimum(length * (1/r + 1/200.), 1.5)
        doses = (a, a, a, agonist * (1+half_gradient), agonist * (1-half_gradient))
        n = int(np.ceil(step / .1))
        sub = step / n
        mats = [_transition(channel, dose, sub / 2) for channel, dose in zip(channels, doses)]
        for _ in range(n):
            half = y + (.5 * sub) * _rhs(cell, y, p, h, floor)
            p = [np.einsum("bi,bij->bj", state, mat) for state, mat in zip(p, mats)]
            y += sub * _rhs(cell, half, p, h, floor)
            p = [np.einsum("bi,bij->bj", state, mat) for state, mat in zip(p, mats)]
        front, back = y[-2:]
        polarity = np.maximum((front - back) / (front + back + 2*m.p_noise), 0.)
        v = m.v_proc_max * polarity / (polarity + m.K_pol)
        if not np.isfinite(v).all():
            raise FloatingPointError("Nonfinite velocity in tip screen")
        last[moving] = v[moving]
        peak = np.maximum(peak, last)
        r = np.maximum(r - step * v / 60., 2.)
        arrival[moving & (r == 2.)] = end
        t = end
    elapsed = np.where(np.isnan(arrival), T, arrival)
    mean = np.divide((40.-r)*60, elapsed, out=np.zeros_like(h), where=elapsed > 0.)
    result = dict(final_um=r, advance_um=40.-r, arrival_s=arrival, mean_um_min=mean,
                  peak_um_min=peak, last_speed_um_min=last)
    return {key: value.reshape(shape) for key, value in result.items()}


def compare_saved():
    """Compare to applicable 10 s BDF cases, without rerunning the full solver."""
    with (ROOT / "results" / "sensing" / "tips.csv").open(encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["sensing"] == "competitive" and float(row["dt_s"]) == 10
                and float(row["bath_uM"]) == 0 and float(row["atp_rel"]) == .01
                and float(row["w_p2y12"]) == 1 and float(row["pi3k_block"]) == 0]
    def column(key):
        return np.array([float(row[key] or "nan") for row in rows])
    pred = batch(column("h"), column("q0"), column("source_uM"), f_adp=column("f_adp"))
    for i, row in enumerate(rows):
        print(f"{row['case']:<22} final_um={pred['final_um'][i]:.4f} "
              f"arrival_s={pred['arrival_s'][i]:.0f}")
    exact_hit = np.isfinite(column("arrival_s"))
    print("Arrival classifications matched:", np.sum(np.isfinite(pred["arrival_s"]) == exact_hit),
          "of", len(rows))
    for key in ("final_um", "arrival_s", "peak_um_min", "last_speed_um_min"):
        print(key, "max absolute discrepancy", np.nanmax(np.abs(pred[key] - column(key))))


if __name__ == "__main__":
    compare_saved()

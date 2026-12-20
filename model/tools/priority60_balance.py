"""Check one-hour Ca accounting in the focal reference equations with active s4.

Run python -B tools/priority60_balance.py from model/ after priority60_fields.py.
For each source, take the final 40 µm field values as a constant uniform bath.
This is a fixed-exposure diagnostic with no motion or feedback to the field.
The membrane integral is computed after solving the unaugmented 88-state ODE.
"""
import csv
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.integrate import solve_ivp
import clear_focal as focal
from priority60_fields import BASE, load


TIME, RADIUS, ENZYME = 3600., 40., 100


def integrate(mc, sol, order):
    """Gauss-Legendre quadrature on each accepted BDF interval.

    Use single-cell current conversion and pump readouts rather than the
    weighted sum of the two state derivatives. e4 = 1 throughout this test.
    """
    width = np.diff(sol.t)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    t = sol.t[:-1, None] + .5*width[:, None]*(1. + nodes)
    y = sol.sol(t.ravel()).T
    f = mc.c.fluxes(y)
    p4 = f["P2X4"] * y[:, mc.iS4]
    membrane = p4 + f["P2X7"] + f["SOCE"] + f["PMCA"] + mc.c.J_pmleak

    def cumulative(rate):
        return np.cumsum(.5*width*(rate.reshape(t.shape) @ weights))

    return cumulative(membrane), cumulative(p4 - f["P2X4"])


def run(mc, source, rtol):
    # Match clear_focal.bdf_signal with a surveillant cell, e12=e4=1,
    # eA=0.05, and zero adenosine and TNF.
    atp, adp = load(source, ENZYME).sample(int(TIME/5), RADIUS)
    compartment = np.ones((1, mc.C))
    loc = mc.loc_weights(np.zeros(1, dtype=int))
    args = (np.array([atp]), atp*compartment, adp*compartment, 0.*compartment,
            np.ones(1), np.array([.05]), np.ones(1), np.zeros(1), loc)
    sol = solve_ivp(mc.rhs_vectorized, (0., TIME), mc.y_rest.copy(), args=args,
                    method="BDF", dense_output=True, vectorized=True,
                    jac_sparsity=mc.jacobian_sparsity(1), rtol=rtol, atol=rtol*1.e-3)
    if not sol.success or sol.t[-1] != TIME:
        raise RuntimeError(sol.message)
    c, er, s4 = sol.y[[mc.c.iCa, mc.c.iER, mc.iS4]]
    cp = mc.c.cp
    if c.min() <= 1.e-6 or er.min() <= 0. or cp.ext_ca != 1. or s4.max() <= 1.:
        raise RuntimeError("Invalid calcium or trafficking state")
    # The clipped drive cannot exceed one for any activation history.
    ceiling = 1. - (mc.mo.f4_max - 1.)*np.expm1(-sol.t/mc.mo.tau_traf)
    if (s4 > ceiling + rtol).any() or (s4 < 1. - rtol).any():
        raise ArithmeticError("Trafficking outside the continuous envelope")
    amount = c + (cp.c1/cp.beta_er)*er
    integral, extra = integrate(mc, sol, 8)
    higher, _ = integrate(mc, sol, 12)
    change = amount[1:]-amount[0]
    residual = change - integral
    quad_diff = np.max(np.abs(higher-integral))
    if not np.isfinite(residual).all() or quad_diff > 1.e-8:
        raise ArithmeticError("Check flux quadrature")
    return dict(source_uM=source, scale=ENZYME, radius_um=RADIUS, bath_atp_uM=atp,
                bath_adp_uM=adp, duration_s=TIME, rtol=rtol, atol=rtol*1.e-3,
                steps=len(integral), initial_s4=s4[0], peak_s4=s4.max(),
                peak_s4_time_s=sol.t[s4.argmax()], final_s4=s4[-1],
                initial_weighted_uM=amount[0], final_weighted_uM=amount[-1],
                weighted_change_uM=change[-1], net_membrane_integral_uM=integral[-1],
                p2x4_trafficking_increment_uM=extra[-1], final_error_uM=residual[-1],
                max_abs_error_uM=np.max(np.abs(residual)), max_quad_diff_uM=quad_diff)


def main():
    mp = focal.params("adapted")
    mo = focal.projected_params(w_rep=2., allow_transitions=False, tnf_on=False,
                                ell_min=5., tau_expr=np.inf)
    mc = focal.morpho.MorphoCells(focal.morpho.load_default(mp), mo)
    rows = []
    for dose in (1000, 3000, 10000):
        for tolerance in (1.e-5, 1.e-9):
            row = run(mc, dose, tolerance)
            rows.append(row)
            print(dose, tolerance, row["peak_s4"], row["max_abs_error_uM"], flush=True)
        if rows[-1]["max_abs_error_uM"] >= rows[-2]["max_abs_error_uM"]:
            raise ArithmeticError("The balance discrepancy did not decrease with refinement")
    with (BASE/"calcium_balance.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

"""Scoped perturbations of the adapted P2Y12 pathway in the clearance assays.

Each worker runs one context at a time. Enter before building the sensor, signal
closure and wall solver. The original model and its cached entries stay intact.
"""
from contextlib import contextmanager
from math import isfinite
from unittest.mock import patch


@contextmanager
def intervention(kind, strength):
    """desens multiplies RA→RAd. sensing is the loss of contrast at saturation."""
    if kind == "none":
        yield
        return
    if kind not in ("desens", "sensing"):
        raise ValueError(f"Unknown intervention {kind}")
    strength = float(strength)
    if not isfinite(strength) or strength < 0. or (kind == "sensing" and strength > 1.):
        raise ValueError("Expected a finite nonnegative multiplier or a loss fraction in [0, 1]")
    if strength == (1. if kind == "desens" else 0.):
        yield
        return
    if kind == "sensing":
        with _contrast(strength):
            yield
    else:
        with _rates(strength):
            yield


@contextmanager
def _contrast(loss):
    import clear_focal as focal

    # Focal and wall both use time_average.Integrated. Modify its readout after
    # temporal integration, preserving the history, center samples and RNG draws.
    sensor = focal.Integrated
    sample = sensor.sample

    def attenuated(self, pts, w_atp, read):
        out = sample(self, pts, w_atp, read)
        ligand = out["B"] + w_atp*out["A"]
        gain = (1.-loss) + loss*self.kd/(self.kd + ligand)
        return dict(out, gx=out["gx"]*gain, gy=out["gy"]*gain)

    with patch.object(sensor, "sample", attenuated):
        yield


@contextmanager
def _rates(multiplier):
    import clear_focal as focal
    import turnover_rates as rates
    import turnover_wall as wall

    # Both table factories cache by preset name. A distinct name for each
    # multiplier prevents a previous adapted lookup from overriding this change.
    key = "desens_" + multiplier.hex()
    base = rates.RATES["adapted"]
    spec = dict(base, des=base["des"]*multiplier)
    focal_lookup, wall_lookup = focal.kinetics, wall.tables

    def redirect(name):
        return key if name == "adapted" else name

    def params(name):
        return rates.params(redirect(name))

    def focal_table(rate, scale):
        return focal_lookup(redirect(rate), scale)

    def wall_table(lib, name):
        return wall_lookup(lib, redirect(name))

    # The C kernels actually use the propagator. Keep their scalar parameter
    # vectors and the BDF generator consistent with its forward rate too.
    nominal = dict(focal.sr.NOMINAL, koff=spec["koff"], des=spec["des"])
    with (patch.dict(rates.RATES, {key: spec}),
          patch.object(focal, "params", params),
          patch.object(focal, "kinetics", focal_table),
          patch.object(focal.sr, "NOMINAL", nominal),
          patch.object(wall, "kinetics", params),
          patch.object(wall, "tables", wall_table)):
        yield

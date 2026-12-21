"""Contact-dependent stabilization of primary shafts in the P2Y12 model.

An environmental patch reports local contact by a primary tip or live daughter.
A reversible memory on each shaft changes its withdrawal and its outgoing
inhibition. No arm is selected or ranked. Run parallel cases in separate processes.
"""
from typing import NamedTuple
from unittest.mock import patch
import numpy as np
import stability as old
from stability import FIRST, FRESH, PAIRED, DT, ac, label
import vesicle

OUT = old.OUT.parent / "contact"
BASELINES = ("original_on", "coupled", "both")
COLAB_CASES = {"primary": ("original_on", "both", "contact", "anchor"),
               "replication": ("original_on", "both", "contact")}


class Patch(NamedTuple):
    local: float = 12.       # incremental withdrawal resistance
    remote: float = 12.      # incremental outgoing inhibition
    on: float = 30.          # build-up time in seconds
    off: float = 600.        # recovery time in seconds
    radius: float = 2.       # micrometres
    daughters: bool = True


CASES = {"contact": Patch(), "anchor": Patch(remote=0.), "broadcast": Patch(local=0.),
         "disabled": Patch(local=0., remote=0.), "silent": Patch(),
         "weak": Patch(local=6., remote=6.), "strong": Patch(local=24., remote=24.),
         "brief": Patch(off=30.), "slow": Patch(on=120.),
         "inner": Patch(radius=1.), "outer": Patch(radius=3.),
         "primaryonly": Patch(daughters=False)}


def design():
    for cohort, cases in COLAB_CASES.items():
        for name in cases:
            yield cohort, name, 10000, 60, FIRST if cohort == "primary" else FRESH
    for stage, groups in (("paired", FIRST), ("freshpairs", FRESH)):
        for name in ("both", "contact"):
            yield stage, name, 10000, 60, groups
    for name in ("anchor", "broadcast", "weak", "strong", "brief", "slow",
                 "inner", "outer", "primaryonly"):
        yield "paired", name, 10000, 60, FIRST
    yield "control", "silent", 0, 60, FIRST
    for name in ("both", "contact"):
        yield "lowpairs", name, 100, 60, FIRST
        for dose in (1000, 3000, 10000):
            yield "speed", name, dose, 40, FIRST


def path(job):
    return old.path(job) if job[1] in BASELINES else OUT / "runs" / (label(job) + ".npz")


def sense(spec, sites, d, center, present):
    """Sense a finite patch at the start of a step. No target vector goes to motion."""
    if not present:
        return np.zeros_like(d, dtype=bool)
    inside = np.sum((sites[:, 1:] - center)**2, axis=-1) <= spec.radius**2
    return inside[:, :6] | (spec.daughters & (d > 0.) & inside[:, 6:])


def response(spec, prev, touched, ext, ret):
    """Add contact resistance to the inherited withdrawal and extension laws."""
    decay = np.exp(-DT / np.where(touched, spec.on, spec.off))
    trace = decay * prev + (1. - decay) * touched
    power = trace**2
    other = np.maximum(0., power.sum(axis=1, keepdims=True) - power)
    # Old extension = 1 / (1 + 12 * cross * ret). Keep the old local
    # protection from inhibition unchanged. Contact never stimulates growth.
    grow = ext / (1. + spec.remote * other * ret * ext)
    withdraw = ret / (1. + spec.local * power)
    return trace, other, grow, withdraw


def simulate(case, dose, radius, groups, *, steps=720, quantiles=False):
    groups = tuple(groups)
    if case in BASELINES:
        return old.simulate(case, dose, radius, groups, steps=steps, quantiles=quantiles)
    spec = CASES[case]
    shape = (steps, 8 * len(groups), 6)
    trace = np.zeros(shape)
    touched = np.zeros(shape, dtype=bool)
    begin = vesicle.VesicleField.begin
    feedback = old.feedback
    count = 0
    queued = False

    def read(env, i, sites, d):
        nonlocal queued
        if i != count or queued:
            raise RuntimeError("Patch sensor out of sync")
        touched[i] = sense(spec, sites, d, ac.au.p.f.focal.CENTER, dose > 0)
        queued = True
        return begin(env, i, sites, d)

    def update(mode, prev, stimulus, actin):
        nonlocal count, queued
        if not queued:
            raise RuntimeError("Missing tip sample")
        z, cross, ext, ret = feedback(mode, prev, stimulus, actin)
        prior = trace[count-1] if count else np.zeros_like(z)
        trace[count], _, growth, withdrawal = response(
            spec, prior, touched[count], ext, ret)
        count += 1
        queued = False
        return z, cross, growth, withdrawal

    with patch.object(vesicle.VesicleField, "begin", read), patch.object(old, "feedback", update):
        data = old.simulate("both" if dose else "silent", dose, radius, groups,
                            steps=steps, quantiles=quantiles)
    if count != steps or queued:
        raise RuntimeError("Patch history incomplete")
    data.update(touched=touched, trace=trace)
    return data

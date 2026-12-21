"""Score six-arm trajectories after simulation, without influencing their motion."""

import numpy as np


TOL = 1.e-8  # µm, for ties and inclusive gain thresholds


def score(tips, soma, dt=5.):
    """Return one array per endpoint, with one entry per cell.

    tips[t, cell, arm, xy] and fixed soma[cell, xy] are in µm relative to
    the source. The first sample is at 0 s and samples are dt seconds apart.
    Leadership uses each arm's length gain from its own initial length, not
    absolute length or distance to the source. A common soma radius cancels.

    sustained requires a gain of >=5 µm and a lead of >=2 µm over the next
    largest gain at every sample from minute 8 through minute 10 for the
    same arm. loose (3, 1) and strict (8, 3) use the same interval.
    any_sustained allows any continuous 2 min window in the first 10 min.

    leader and nearest are zero-based arm IDs (-1 for no sustained leader
    or a tied initial nearest arm). nearest_match, progress_um and toward
    are NaN when undefined. Positive progress means the sustained leader
    moved closer to the source between 0 and 10 min. share gives the largest
    positive net gain divided by all positive net gains at 10 min, or zero
    without positive growth. contact and restricted_min use the whole run.
    """
    tips = np.asarray(tips, dtype=float)
    soma = np.asarray(soma, dtype=float)
    if tips.ndim != 4 or tips.shape[2:] != (6, 2) or soma.shape != (tips.shape[1], 2):
        raise ValueError("Expected tips (time, cells, 6, 2) and soma (cells, 2)")
    if not np.isfinite(tips).all() or not np.isfinite(soma).all():
        raise ValueError("All positions must be finite")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Expected a finite positive time step")
    span = round(120./dt)
    if span < 1 or abs(span*dt - 120.) > 1.e-8:
        raise ValueError("The 120 s window must contain a whole number of steps")
    end = 5*span
    if len(tips) <= end:
        raise ValueError("Scoring requires at least 10 minutes including both endpoints")

    length = np.linalg.norm(tips[:end+1] - soma[:, None, :], axis=-1)
    gain = length - length[:1]
    runner = np.partition(gain, -2, axis=-1)[..., -2]

    def qualified(min_gain, min_margin):
        return ((gain >= min_gain-TOL) &
                (gain - runner[..., None] >= min_margin-TOL))

    # Keep the arm dimension through each test so switching arms breaks the run.
    primary = qualified(5., 2.)
    selected = primary[-span-1:].all(axis=0)
    sustained = selected.any(axis=1)
    leader = np.where(sustained, selected.argmax(axis=1), -1)
    cumulative = primary.cumsum(axis=0)
    windows = cumulative[span:] - np.concatenate(
        [np.zeros_like(cumulative[:1]), cumulative[:-span-1]], axis=0)
    any_sustained = (windows == span+1).any(axis=(0, 2))

    largest = gain[-1].max(axis=1)
    total = np.maximum(gain[-1], 0.).sum(axis=1)
    share = np.divide(np.maximum(largest, 0.), total, out=np.zeros_like(total), where=total > TOL)
    dist = np.linalg.norm(tips, axis=-1)
    closest = dist[0] <= dist[0].min(axis=1, keepdims=True)+TOL
    nearest = np.where(closest.sum(axis=1) == 1, closest.argmax(axis=1), -1)
    progress = np.where(sustained, ((dist[0]-dist[end])*selected).sum(axis=1), np.nan)
    hit = dist.min(axis=2) <= 2.
    contact = hit.any(axis=0)
    first = np.where(contact, hit.argmax(axis=0), len(tips)-1)
    return dict(sustained=sustained, any_sustained=any_sustained,
                loose=qualified(3., 1.)[-span-1:].all(axis=0).any(axis=1),
                strict=qualified(8., 3.)[-span-1:].all(axis=0).any(axis=1),
                leader=leader, nearest=nearest,
                nearest_match=np.where(sustained & (nearest >= 0), leader == nearest, np.nan),
                progress_um=progress, toward=np.where(sustained, progress > TOL, np.nan),
                max_gain_um=largest, margin_um=largest-runner[-1], share=share,
                contact=contact, restricted_min=first*(dt/60.))

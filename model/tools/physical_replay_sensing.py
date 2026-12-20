"""Check actual receptor sampling in the single-radius ATP replays.

Record concentrations read by PatchSensor before each 5 s step, then
reconstruct them from archived XY positions and the same imposed field.
Each sample has a soma center, six tip centers and 24 flanking probes.
The instantaneous 1800 s snapshot never drives motion and is excluded.
"""
from contextlib import contextmanager
from unittest.mock import patch
from kinematics_replay import focal, positions
from receptor_field import Patches, directions
from turnover_field import Radial
import numpy as np


@contextmanager
def capture():
    """Observe the two local reads without modifying ligand or RNG streams."""
    read = Radial.concentrations
    recorded = []

    def keep(field, pts, step=None):
        values = read(field, pts, step)
        if step is None and field.index < 360:
            index, part = divmod(len(recorded), 2)
            if field.index != index or pts.shape != (8*(7, 24)[part], 2):
                raise ValueError("Unexpected sensing step or patch geometry")
            recorded.append(np.stack(values[:2], axis=-1).reshape(8, -1, 2))
        return values

    with patch.object(Radial, "concentrations", keep):
        yield recorded


def samples(tips, radius, profile, recorded=None):
    """Return ATP and ADP in µM at all sensor positions, in read order."""
    xy = tips[:-1]+focal.CENTER
    soma = np.broadcast_to(positions(radius)[None, :, None, :], (360, 8, 1, 2))
    centers = np.concatenate([soma, xy], axis=2)
    axes = directions(centers.reshape(-1, 7, 2)).reshape(360, 8, 6, 4, 2)
    probes = xy[..., None, :]+.5*Patches().span*axes
    sites = np.concatenate([centers, probes.reshape(360, 8, 24, 2)], axis=2)
    distance = np.linalg.norm(sites-focal.CENTER, axis=-1)
    if distance.max() > profile.radii[-1]:
        raise ValueError("Probe outside the stored field")
    result = np.stack([np.stack(profile.sample(i, r), axis=-1)
                       for i, r in enumerate(distance)])
    if not np.isfinite(result).all() or np.any(result < 0.):
        raise ValueError("Nonphysical nucleotide concentration")
    if recorded is not None:
        if len(recorded) != 720:
            raise ValueError("Incomplete center or probe recording")
        actual = np.concatenate([recorded[::2], recorded[1::2]], axis=2)
        np.testing.assert_allclose(result, actual, rtol=1e-11, atol=1e-10)
    return result


def summarize(tips, values, atp_rel):
    """Pool equally over pre-step cell-times and, within each site, its probes.

    Approach ends at a cell's first tip within 2 µm. Late includes all cells
    at 1200..1795 s, even those that never arrive or subsequently depart.
    Nearest tip is determined anew at each sample, independent of motor state.
    """
    distance = np.linalg.norm(tips[:-1], axis=-1)
    nearest = distance.argmin(axis=2)
    near = (np.arange(360)[:, None], np.arange(8)[None, :], nearest)
    centers = values[:, :, 1:7]
    probes = values[:, :, 7:].reshape(360, 8, 6, 4, 2)
    before = ~np.logical_or.accumulate(distance.min(2) <= 2., axis=0)
    late = np.broadcast_to(np.arange(360)[:, None] >= 240, before.shape)
    sites = dict(soma=values[:, :, 0], nearest_tip=centers[near],
                 nearest_probes=probes[near], all_tips=centers, all_probes=probes)
    for phase, use in (("approach", before), ("late", late)):
        for site, local in sites.items():
            a, b = local[use].reshape(-1, 2).T
            agonist = b+atp_rel*a
            positive = agonist > 0.
            share = b[positive]/agonist[positive]
            row = dict(phase=phase, site=site, cell_steps=int(use.sum()), n=int(a.size),
                       n_positive=int(share.size))
            for key, x in (("atp", a), ("adp", b), ("adp_share", share)):
                p = np.percentile(x, (5, 50, 95)) if x.size else (np.nan,)*3
                row.update({f"{key}_p{k}":v for k, v in zip((5, 50, 95), p, strict=True)})
            yield row

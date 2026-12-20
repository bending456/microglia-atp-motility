"""Replay hot and reference holdout layouts in the full solver."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import argparse
import hashlib
import numpy as np
from transfer_cue import transfer_id, Integrated
from run_receptor import (RADII, OUT, positions, PointField, PatchSensor, projected_params,
                          tip_speed_params, simulate_morpho, focal)

# First and last additional seeds, always the full set of starting radii.
CASES = [(10000, .30, tau, s, r) for tau, s, r in product((0,30),(14,19),RADII)]
CASES += [(d, ratio, 30, 14, r) for d, ratio in ((100,.30),(10000,.50)) for r in RADII]


def version():
    h = hashlib.sha256(transfer_id().encode())
    h.update(Path(__file__).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def run(case):
    dose, ratio, tau, seed, r = case
    mo = projected_params(w_rep=2., allow_transitions=False, tnf_on=False)
    mp = tip_speed_params()
    sensor = Integrated(mp,mo,seed,tau=tau) if tau else PatchSensor(mp,mo,seed)
    d = simulate_morpho(n_cells=8,T=1800.,dt=5.,seed=seed,mp=mp,mo=mo,
                        field=PointField(sensor,dose,ratio),tp=focal.TISSUE,initial_soma=positions(r),
                        save_every=5.,field_every=1800.,fast_jacobian=True)
    np.testing.assert_array_equal(d['t'],5.*np.arange(361))
    np.testing.assert_array_equal(d['soma'],np.broadcast_to(positions(r),d['soma'].shape))
    assert d['ell'].max() <= 60.000001 and d['ell'].sum(axis=2).max() <= 240.000001
    gap = np.linalg.norm(d['tips']-focal.CENTER,axis=-1).min(axis=2)
    assert gap.shape == (361,8) and np.isfinite(gap).all()
    counts = (gap<=2.).sum(axis=1)
    print(case, counts.max(), counts[-120:].mean(), flush=True)
    return gap


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--out',type=Path,default=OUT/'holdout_bdf.npz')
    a = p.parse_args()
    print(version(),len(CASES),'runs',flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        values = list(pool.map(run,CASES))
    np.savez_compressed(a.out, fingerprint=version(), cases=CASES, gaps=values)

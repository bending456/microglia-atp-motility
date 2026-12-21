"""Check compiled P2Y12 return rules on two prescribed inputs. No motility run.

Cell 0 has constant geometry and uniform ligand at a kinetic lookup node.
Cell 1 has changing shaft lengths, graded ligand and a growing/retracting
daughter. Capture is disabled to isolate return state from receptor amount.
"""
from recycle import ArmSignal, tree, variant
import emergence_signal as signal
import numpy as np


def main():
    f = signal.p.f
    ell = np.full((2, 6), 25.)
    modes = {"rest": 1., "half": .5, "local": 0.}
    models = {}
    for mode in modes:
        m = ArmSignal(f.params("adapted"), f.projected_params(), np.ones(2),
                      ell, 10000., cfg=tree.Membrane(capture=0.))
        m.branch_step = variant(mode)[0].ramified_step
        models[mode] = m
    ref = models["rest"]
    node = 1706
    ligand = ref.scale * f.sr.GRID[node]
    transition = ref.tables[3][node].reshape(4, 4)
    rest = ref.rest[32:36]
    expected = {mode: rest.copy() for mode in modes}
    rate = 5. / ref.cfg.substeps * ref.cfg.recycle12
    err = np.zeros(4)
    for i in range(72):
        ell[1] = 25. + 3. * np.sin(i/12. + np.arange(6))
        d = np.zeros_like(ell)
        d[1, 4] = max(0., 4.1 - .2 * abs(i-36))
        a = np.full((2, 7), 10.)
        b = np.full_like(a, ligand - .1)  # ADP + 0.01 ATP = ligand
        a[1] = np.linspace(8., 100., 7) * (1. + .3*np.sin(i/10.))
        b[1] = np.linspace(1., 20., 7)

        def sample(mid):
            return tuple(x[:, :1, None] + (x[:, 1:, None]-x[:, :1, None])*mid
                         for x in (a, b))

        child = sample(np.array([.75, .8, .85]))
        for mode, alpha in modes.items():
            m = models[mode]
            m(ell, dict(A=a, B=b), sample, d, child)
            # Uniform cell: each bin remains at basal density. The fraction
            # renewed per implicit exchange is r/(1+r), of which alpha resets.
            x = expected[mode]
            for _ in range(m.cfg.substeps):
                x = x @ transition
                x += alpha * rate / (1. + rate) * (rest - x)
            expected[mode] = x
            pop = m.pop[0, :61, :4]
            err = np.maximum(err, [abs(m.counts()-ref.counts()).max(),
                                   abs(m.pool-ref.pool).max(),
                                   abs(m.pop[..., 4:]-ref.pop[..., 4:]).max(),
                                   abs(pop/pop.sum(1, keepdims=True)-x).max()])
        if i == 36:
            assert ref.active[1, 4] and not ref.active[0].any()
            report(models, 1, tree.TIPS[11], 10, "Daughter at 180–185 s")
    assert not ref.active.any()
    report(models, 0, tree.TIPS[1], 0, "Unbranched primary at 360 s")
    np.testing.assert_allclose(err, 0., rtol=0., atol=1.e-10)
    print("Max absolute discrepancies (site amounts, pools, P2X4 states, reference fractions):", err)


def report(models, cell, site, tip, label):
    p = np.stack([m.pop[cell, site, :4] for m in models.values()])
    active = p[:, 1] / p.sum(1)
    gi = np.array([m.local_gi[cell, tip] for m in models.values()])
    print(label, "rest/half/local, RA/total", active, "Gi", gi)
    assert (np.diff(active) < -1.e-5).all() and (np.diff(gi) < -1.e-5).all()


if __name__ == "__main__":
    main()

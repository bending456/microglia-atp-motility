"""Symmetry, causality and integration checks for the contact patch."""
import itertools
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import contact as c


class ContactTests(unittest.TestCase):
    def test_relabel_all_arms(self):
        perm = np.array(list(itertools.permutations(range(6))))
        touch = np.array([True, True, False, True, False, False])[perm]
        h = np.linspace(0, 1, 6)[perm]
        f, r = np.linspace(.1, .9, 6)[perm], np.linspace(.88, .2, 6)[perm]
        for spec in c.CASES.values():
            for field in c.response(spec, h, touch, f, r):
                np.testing.assert_allclose(field, field[0, perm], atol=2.e-14, rtol=0.)

    def test_simultaneous_contacts_and_cell_isolation(self):
        h = np.zeros((3, 6))
        touch = np.array([[1]*6, [0]*6, [0, 1, 0, 0, 1, 0]], bool)
        one = np.ones_like(h)
        trace, cross, grow, retract = c.response(c.Patch(), h, touch, one, one)
        for field in (trace, cross, grow, retract):
            self.assertEqual(np.ptp(field[0]), 0.)
            self.assertEqual(field[2, 1], field[2, 4])
        np.testing.assert_array_equal(grow[1], 1.)
        np.testing.assert_array_equal(retract[1], 1.)
        self.assertTrue(grow[2, 0] < grow[2, 1] < 1.)

    def test_local_anchor_and_exclusion_of_self(self):
        h = np.zeros((1, 6))
        touch = h.astype(bool)
        touch[:, 3] = True
        f, r = h + .8, h + .45
        for name in ("contact", "anchor", "broadcast", "disabled"):
            spec = c.CASES[name]
            _, _, growth, withdrawal = c.response(spec, h, touch, f, r)
            np.testing.assert_array_equal(growth[touch], f[touch])
            np.testing.assert_array_equal(withdrawal[~touch], r[~touch])
            self.assertEqual(bool((growth[~touch] < f[~touch]).all()), bool(spec.remote))
            self.assertEqual(bool((withdrawal[touch] < r[touch]).all()), bool(spec.local))

    def test_pulse_and_release(self):
        zero = np.zeros((1, 6))
        trace = zero.copy()
        for steps, on, ref in ((6, True, 1-np.exp(-1.)), (120, False, (1-np.exp(-1.))*np.exp(-1.))):
            for _ in range(steps):
                trace, _, _, _ = c.response(c.Patch(), trace, np.full_like(zero, on, bool), zero, zero)
            np.testing.assert_allclose(trace, ref, atol=1.e-14, rtol=0.)

    def test_sensor_boundary_translation_and_daughters(self):
        sites = np.full((1, 13, 2), 20.)
        sites[:, 1] = [2., 0.]
        sites[:, 2] = [2.0001, 0.]
        sites[:, 7:] = 0.
        d = np.zeros((1, 6))
        d[0, 3] = .1
        for origin in (np.array([0., 0.]), np.array([-12., 56.])):
            for allow in (True, False):
                spec = c.Patch(daughters=allow)
                np.testing.assert_array_equal(c.sense(spec, sites+origin, d, origin, True),
                                              [[1, 0, 0, allow, 0, 0]])
                self.assertFalse(c.sense(spec, sites+origin, d, origin, False).any())

    def test_no_effect_before_first_contact_and_disabled_parity(self):
        # All cells in a preparation can interact. Test the preparation as a whole.
        args = (10000, 40, c.FIRST[:1])
        ref, active, disabled = (c.simulate(name, *args, steps=140, quantiles=True)
                                 for name in ("both", "contact", "disabled"))
        t = int(np.flatnonzero(active["touched"].any((1, 2)))[0])
        self.assertTrue(0 < t < 139)
        self.assertFalse(active["trace"][:t].any())
        self.assertTrue(active["trace"][t].any())
        self.assertTrue((active["tips"][t+1:] != ref["tips"][t+1:]).any())
        for key in ("tips", "length", "angle", "enabled", "pool", "extend_factor", "retract_factor"):
            np.testing.assert_array_equal(ref[key], disabled[key])
            stop = t + (key in ("tips", "length", "angle", "pool"))
            np.testing.assert_array_equal(ref[key][:stop], active[key][:stop])


if __name__ == "__main__":
    unittest.main()

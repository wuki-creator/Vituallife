"""Run from repository root with python -m unittest discover fusion."""
import unittest
import numpy as np
from spectrum import blend, wave
from bands import recalibrate


class Checks(unittest.TestCase):
    def test_residual_and_cis(self):
        rng = np.random.default_rng(8)
        mag = rng.normal(size=(10, 8))
        alt = rng.normal(size=mag.shape)
        mu = mag.mean(0)
        vec, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        cal = mag[:6].copy()
        cis = np.arange(6)
        cal[cis, cis] = 1.e4
        for k in (1, 4):
            for out, beta in recalibrate(mag, alt, mu, vec, cal, cis, k):
                np.testing.assert_array_equal(out, mag[6:])
                np.testing.assert_array_equal(beta, np.zeros_like(beta))

    def test_relabel(self):
        rng = np.random.default_rng(32)
        features = [rng.normal(size=(61, 10))]
        tr = np.arange(49)
        q = np.arange(49, 61)
        y = rng.normal(size=(49, 32))
        order = rng.permutation(32)
        a, _ = wave(features, tr, q, y, 0)
        b, _ = wave(features, tr, q, y[:, order], 0)
        for k in ('flat', 'wave'):
            np.testing.assert_allclose(a[k][:, order], b[k], atol=1.e-9)
        # No dependency on other held-out covariates.
        features[0][q[-1]] *= 100
        c, _ = wave(features, tr, q, y, 0)
        np.testing.assert_allclose(a['wave'][:-1], c['wave'][:-1], atol=1.e-9)

    def test_blend(self):
        mag = np.zeros((3, 2))
        alt = np.ones_like(mag)
        cis = np.array([0, -1])
        y = np.array([[123., .5], [.25, .75]])
        p, a = blend(mag, alt, y, cis)
        self.assertEqual(a, .5)
        np.testing.assert_allclose(p, [[.5, .5]])
        for scale, expected in [(-1., 0.), (2., 1.)]:
            self.assertEqual(blend(mag, alt, np.full_like(y, scale), cis)[1], expected)
        self.assertEqual(blend(mag, mag, y, cis)[1], 0.)

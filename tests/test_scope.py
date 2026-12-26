"""Small mathematical checks, independent of any saved numerical results."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.common import excess_risk
from experiments.hyperspectral import auc
from experiments.portfolio import min_variance, solve_path
from scope import estimate, gaussian_target, plugin_radii, shrink
from scope.benchmarks import ledoit_wolf
from scope.estimators import decompose, w_coefficients
from scope.validation import path, refit, select_coefficients, validation_loss

# Table 2, for spectra in an aligned eigenbasis.
DIVERGENCE = {
    "KL": lambda a, b: 0.5 * np.sum(a / b - 1 - np.log(a / b)),
    "W": lambda a, b: np.sum((np.sqrt(a) - np.sqrt(b)) ** 2),
    "SS": lambda a, b: 0.5 * np.sum(b / a + a / b - 2),
    "WF": lambda a, b: np.sum((a - b) ** 2 / b),
}
DERIVATIVE = {
    "KL": lambda a, b: 0.5 * (1 / b - 1 / a),
    "W": lambda a, b: 1 - np.sqrt(b / a),
    "SS": lambda a, b: 0.5 * (1 / b - b / a**2),
    "WF": lambda a, b: 2 * (a - b) / b,
}


class TestScope(unittest.TestCase):
    def setUp(self):
        self.b = np.array([0.3, 0.9, 2.0, 5.0])
        self.v = np.linalg.qr(np.random.default_rng(12).normal(size=(4, 4)))[0]

    def test_kkt_and_saturation(self):
        b, r = self.b, 1.4
        for key, divergence in DIVERGENCE.items():
            with self.subTest(key=key):
                limit = divergence(r * np.ones_like(b), b)
                rho = 0.21 * limit
                a = shrink(b, rho, key, r)
                assert_allclose(divergence(a, b), rho, rtol=1.0e-9)
                gamma = (1 / a - a / r**2) / DERIVATIVE[key](a, b)
                self.assertGreater(gamma.min(), 0.0)
                assert_allclose(gamma, gamma[0], rtol=1.0e-9)
                self.assertTrue(np.all((a - b) * (r - a) > 0))
                assert_allclose(shrink(b, 2 * limit, key, r), r)
                assert_allclose(shrink(b, 0.0, key, r), b)

    def test_matrix_pair_and_rotation(self):
        b, v = self.b, self.v
        nominal = (v * b) @ v.T
        for key in DIVERGENCE:
            a = shrink(b, 0.04, key, 2.0)
            cov, prec = estimate(nominal, 0.04, 0.25, key)
            assert_allclose(cov, (v * a) @ v.T, atol=1.0e-11)
            assert_allclose(cov @ prec, np.eye(len(b)), atol=1.0e-11)

    def test_singular_nominal(self):
        b = np.array([0.0, 0.0, 0.3, 2.0])
        sample = (self.v * b) @ self.v.T
        cov, prec = estimate(sample, 0.1, 0.25)
        self.assertGreater(np.linalg.eigvalsh(cov).min(), 0.0)
        assert_allclose(cov @ prec, np.eye(4), atol=1.0e-11)
        for key in ("KL", "SS", "WF"):
            with self.assertRaises(ValueError):
                estimate(sample, 0.1, 0.25, key)

    def test_corollary_two(self):
        b = self.b
        m = np.array(
            [
                0.25 + sum(0.5 * (y / (x + y)) ** 2 for j, y in enumerate(b) if j != i)
                for i, x in enumerate(b)
            ]
        )
        assert_allclose(w_coefficients(b), m)
        default = plugin_radii(b, 23)
        supplied = plugin_radii(b, 23, np.sqrt(np.mean(b**2)))
        corrected = gaussian_target(b, 23)
        for key, val in default.items():
            self.assertAlmostEqual(val, supplied[key])
            self.assertAlmostEqual(
                plugin_radii(b, 46, corrected)[key] * 4, plugin_radii(b, 23, corrected)[key]
            )

    def test_target_and_rescaling(self):
        b, m = self.b, 23
        t = m * (m * sum(b**2) - sum(b) ** 2) / (len(b) * (m - 1) * (m + 2))
        r = gaussian_target(b, m)
        self.assertAlmostEqual(r**2, t)
        self.assertAlmostEqual(gaussian_target(np.ones(4), m), 1.0)
        scale = 7.0
        self.assertAlmostEqual(gaussian_target(scale * b, m), scale * r)
        original = plugin_radii(b, m, r)
        scaled = plugin_radii(scale * b, m, scale * r)
        for key, rho in original.items():
            factor = scale if key in ("W", "WF") else 1.0
            self.assertAlmostEqual(scaled[key], factor * rho)
            assert_allclose(
                shrink(scale * b, scaled[key], key, scale * r),
                scale * shrink(b, rho, key, r),
            )

    def test_domain_checks(self):
        with self.assertRaises(ValueError):
            estimate(np.diag([0.0, 1.0]), 0.0, 1.0)
        with self.assertRaises(ValueError):
            estimate(np.diag([-0.1, 1.0]), 0.1, 1.0)
        with self.assertRaises(ValueError):
            gaussian_target(self.b, 1)
        with self.assertRaises(ValueError):
            plugin_radii(np.ones(4), 15)
        with self.assertRaises(ValueError):
            plugin_radii([0.0, 1.0], 15)

    def test_direct_matrix_risk(self):
        a, v = self.b, self.v
        pop = np.arange(1.0, 5.0)
        cov = (v * a) @ v.T
        truth = np.diag(pop)
        omega = 0.7
        q = np.linalg.solve(cov, truth)
        loss = (
            np.trace(q)
            - np.linalg.slogdet(q)[1]
            - len(a)
            + 0.5 * omega * np.linalg.norm(cov - truth) ** 2
        )
        self.assertAlmostEqual(excess_risk(a, (v * v).T @ pop, pop, omega), loss / len(a))


class TestExperiments(unittest.TestCase):
    def test_null_space_and_cv(self):
        for n in (15, 20, 30):
            with self.subTest(n=n):
                x = np.random.default_rng(8).normal(size=(n, 20))
                b, _, _, m = decompose(x)
                self.assertEqual(np.count_nonzero(b == 0), max(0, 20 - n))
                alpha = select_coefficients(x, np.array_split(np.arange(n), 5))
                self.assertEqual("W-DRCOE" in alpha, n >= 20)
                fits = refit(b, m, alpha, gaussian_target(b, m))
                fits.update(ledoit_wolf(b, x, m))
                self.assertTrue(all(np.all(a > 0) for a in fits.values()))
                self.assertAlmostEqual(fits["LW-Q"].sum(), b.sum())

    def test_wasserstein_parameterization(self):
        b = np.array([0.0, 0.25, 1.0, 2.0, 3.0])
        r = 1.8
        a, rho = path(b, [0.02, 0.15, 0.8, np.inf], "W-SCOPE", r)
        self.assertTrue((np.diff(rho) > 0).all())
        for fitted, radius in zip(a, rho, strict=True):
            assert_allclose(fitted, shrink(b, radius, "W", r), rtol=1.0e-9)

    def test_benchmark_paths(self):
        b = np.array([0.0, 0.25, 1.0, 2.0])
        z = np.array([0.0, 0.1, 1.2])
        for method in ("WISE", "W-DRCOE"):
            a, rho = path(b, z, method)
            u = np.sqrt(a / b.mean())
            y = np.sqrt(b / b.mean())
            assert_allclose(a[0], b)
            assert_allclose(rho, np.sum((np.sqrt(a) - np.sqrt(b)) ** 2, axis=1))
            if method == "WISE":
                assert_allclose(u * (u - y), np.broadcast_to(z[:, None], u.shape), atol=1e-14)
            else:
                assert_allclose(u + z[:, None] * u**3, np.broadcast_to(y, u.shape))

    def test_validation_loss(self):
        x = np.random.default_rng(5).normal(size=(25, 6))
        b, v, _, m = decompose(x[:20])
        val = x[20:].T @ x[20:] / 5
        r = gaussian_target(b, m)
        a = shrink(b, 0.1, "W", r)
        cov = (v * a) @ v.T
        loss = np.linalg.slogdet(cov)[1] + np.trace(np.linalg.solve(cov, val))
        loss += (np.sum(cov**2) - 2 * np.sum(cov * val)) / (2 * r**2)
        score = validation_loss(a, np.diag(v.T @ val @ v), 1 / r**2)
        self.assertAlmostEqual(score, loss / len(b))

    def test_auc_ties(self):
        self.assertEqual(auc(np.array([0, 1, 0, 1]), np.ones(4)), 0.5)

    def test_portfolio_solvers(self):
        b = np.arange(1.0, 6.0)
        weights, _ = solve_path(np.eye(5), b[None, :])
        w, _ = min_variance(np.eye(5), b)
        assert_allclose(weights[0], w)
        assert_allclose(w, (1 / b) / np.sum(1 / b))

    def test_singular_portfolio_fold(self):
        x = np.random.default_rng(15).normal(size=(8, 9))
        b, v, xc, m = decompose(x, centered=True)
        self.assertEqual(m, 7)
        self.assertEqual(np.sum(b == 0), 2)
        assert_allclose((v * b) @ v.T, xc.T @ xc / m, atol=1e-14)
        a, _ = path(b, [0.0, 0.1, 1.0], "W-DRCOE")
        weights, _ = solve_path(np.ascontiguousarray(v), a)
        for spectrum, w in zip(a, weights, strict=True):
            self.assertTrue(np.all(w >= 0))
            self.assertAlmostEqual(w.sum(), 1.0)
            marginal = (v * spectrum) @ v.T @ w
            self.assertAlmostEqual(marginal.min(), w @ marginal)


if __name__ == "__main__":
    unittest.main()

"""Recompute the core statistics using direct matrices and raw observations."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments import ab
from scope import estimate, gaussian_target, plugin_radii


class MetricChecks(unittest.TestCase):
    def test_pair_direct(self):
        rng = np.random.default_rng(92)
        x, y = rng.normal(size=(2, 55, ab.P))
        directions, diff, total = ab.fit_pair(x, y)
        sa, sb = np.cov(x.T), np.cov(y.T)
        assert_allclose(total, sa + sb, atol=1e-13)
        assert_allclose(diff, y.mean(0) - x.mean(0))
        assert_allclose(np.linalg.norm(directions, axis=1), 1)
        for i in range(len(ab.TUNED)):
            assert_allclose(
                directions[len(ab.FIXED) + i * len(ab.GRID)], directions[0], atol=1e-12
            )
        for method in ab.SCOPE_METHODS:
            name = method.removesuffix("-SCOPE")
            fitted = []
            for s in (sa, sb):
                b = np.linalg.eigvalsh(s)
                m = len(x) - 1
                q = m * (m * np.trace(s @ s) - np.trace(s) ** 2) / (ab.P * (m - 1) * (m + 2))
                r = np.sqrt(max(q, (np.trace(s) / ab.P) ** 2))
                self.assertAlmostEqual(gaussian_target(b, m), r)
                rho = plugin_radii(b, len(x), r)[name]
                fitted.append(estimate(s, rho, 1 / r**2, name)[0])
            u = np.linalg.solve(sum(fitted), diff)
            assert_allclose(
                directions[ab.FIXED.index(method)], u / np.linalg.norm(u), atol=1e-10
            )

    def test_leave_pairs_out(self):
        rng = np.random.default_rng(23)
        k = ab.K
        p, n = 6, 23
        x, y = rng.normal(size=(2, k, n, p))
        diff = y.mean(axis=1) - x.mean(axis=1)
        covariance = np.array([np.cov(a.T) + np.cov(b.T) for a, b in zip(x, y, strict=True)])
        unit = rng.normal(size=(k, 4, p))
        unit /= np.linalg.norm(unit, axis=2, keepdims=True)
        actual = ab.cv_scores(unit, diff, covariance, n)
        held_out = []
        for ids in np.split(np.arange(k), 5):
            trained = np.delete(unit, ids, axis=0).mean(axis=0)
            a, b = x[ids] @ trained.T, y[ids] @ trained.T
            held_out.append(
                (b.mean(axis=1) - a.mean(axis=1))
                / np.sqrt((a.var(axis=1, ddof=1) + b.var(axis=1, ddof=1)) / n)
            )
        assert_allclose(actual, np.concatenate(held_out).mean(axis=0), atol=1e-12)

    def test_separate_calibration_and_refit(self):
        rng = np.random.default_rng(25)
        p, n = 7, 55
        count = len(ab.FIXED) + len(ab.TUNED) * len(ab.GRID)
        unit = rng.normal(size=(ab.K, count, p))
        unit /= np.linalg.norm(unit, axis=2, keepdims=True)
        shift = rng.normal(size=(ab.K, p))
        cov = np.broadcast_to(np.eye(p), (ab.K, p, p))
        w, coefficients = ab.learn(list(zip(unit, shift, cov, strict=True)), n)
        for j, name in enumerate(ab.TUNED):
            first = len(ab.FIXED) + j * len(ab.GRID)
            candidates = unit[:, first : first + len(ab.GRID)]
            best = ab.cv_scores(candidates, shift, cov, n).argmax()
            self.assertEqual(coefficients[j], ab.GRID[best])
            assert_allclose(w[:, ab.METHODS.index(name)], candidates[:, best].mean(axis=0))

    def test_auc_direct(self):
        rng = np.random.default_rng(16)
        la, lb = ab.population(rng), ab.population(rng)
        shift = rng.normal(size=ab.P) / 90
        w = rng.normal(size=(ab.P, 3))
        result = ab.evaluate(np.random.default_rng(33), la, lb, shift, w)
        test = np.random.default_rng(33)
        dims = (ab.N_AB + ab.N_AA, ab.N_TEST, ab.P)
        x = test.normal(size=dims) @ la.T
        noise = test.normal(size=dims)
        y = np.r_[noise[: ab.N_AB] @ lb.T + shift, noise[ab.N_AB :] @ la.T]
        z = []
        for a, b in zip(x, y, strict=True):
            diff = b.mean(axis=0) - a.mean(axis=0)
            variance = (np.cov(a.T) + np.cov(b.T)) / ab.N_TEST
            z.append((diff @ w) / np.sqrt(np.diag(w.T @ variance @ w)))
        z = np.array(z)
        pair = z[: ab.N_AB, None] - z[None, ab.N_AB :]
        auc = ((pair > 0) + 0.5 * (pair == 0)).mean(axis=(0, 1))
        np.testing.assert_array_equal(auc, result)


if __name__ == "__main__":
    unittest.main()

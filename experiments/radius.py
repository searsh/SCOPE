"""Section 5.1. Two-stage grid search and log–log regression (Figure 2)."""

import numpy as np
from numba import njit
from scipy.stats import special_ortho_group

from scope.estimators import DEGREES, DIVERGENCES, _solve

from .common import parallel, write_csv

P = 5
REPS = 50
SAMPLE_SIZES = range(10, 151)
SEED = 3117
WF_SEED = 3219
METHODS = ("KL", "W", "SS", "WF")
BASIS = special_ortho_group.rvs(P, random_state=SEED)
TRUTH = BASIS.T @ np.diag(np.arange(1.0, P + 1)) @ BASIS
TAU = P / np.sum(TRUTH**2)
COARSE = np.logspace(-5, np.log10(2000.0), 25)


def samples(n, count, seed, stage):
    """Generate independent batches of 50 uncentered sample covariances."""
    rng = np.random.default_rng([seed, n, stage])
    x = rng.multivariate_normal(np.zeros(P), TRUTH, size=(count, REPS, n))
    b, v = np.linalg.eigh(x.swapaxes(-1, -2) @ x / n)
    d = np.sum(v * (TRUTH @ v), axis=-2)
    return b, d


@njit(cache=True)
def best_radius(b, d, grid, k):
    """Evaluate the combined loss using the empirical target and population weight."""
    scores = np.empty(len(grid))
    for i, rho in enumerate(grid):
        batch = i if len(b) > 1 else 0
        total = 0.0
        for j in range(b.shape[1]):
            spectrum = b[batch, j]
            projected = d[batch, j]
            r = np.sqrt(np.mean(spectrum * spectrum))
            a = r * _solve(spectrum / r, rho / r ** DEGREES[k], k)[0]
            total += np.sum(np.log(a) + projected / a + 0.5 * TAU * (a * a - 2 * a * projected))
        scores[i] = total / b.shape[1]
    return grid[np.argmin(scores)]


def sweep(n):
    # KL, W and SS share a set of draws across candidate radii. The WF
    # panel uses one independent batch per radius and search stage.
    shared = samples(n, 1, SEED, 0)
    selected = []
    for name in METHODS:
        k = DIVERGENCES.index(name)
        batch = samples(n, len(COARSE), WF_SEED, 0) if name == "WF" else shared
        center = np.log10(best_radius(*batch, COARSE, k))
        fine = np.logspace(max(-5, center - 0.5), min(np.log10(2000.0), center + 0.5), 20)
        if name == "WF":
            batch = samples(n, len(fine), WF_SEED, 1)
        selected.append(best_radius(*batch, fine, k))
    return selected


def run(folder, jobs):
    from .plots import loglog

    values = np.array(parallel(sweep, SAMPLE_SIZES, jobs))
    write_csv(
        folder / "figure2_radii.csv",
        ("n", *METHODS),
        ((n, *row) for n, row in zip(SAMPLE_SIZES, values, strict=True)),
    )
    x = np.log(np.array(SAMPLE_SIZES))
    fits = []
    for name, y in zip(METHODS, np.log(values.T), strict=True):
        a, b = np.polyfit(x, y, 1)
        r2 = 1 - np.sum((y - a * x - b) ** 2) / np.sum((y - y.mean()) ** 2)
        fits.append((name, a, b, r2))
        loglog(folder, name, x, y, a, b, r2)
    write_csv(
        folder / "figure2_regression.csv", ("method", "slope", "intercept", "R_squared"), fits
    )

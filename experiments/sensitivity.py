"""Section 5.4. Profile risk at common absolute Wasserstein radii (Figure 4)."""

import numpy as np
from numba import config, njit, prange, set_num_threads
from scipy.optimize import brentq, minimize_scalar

from scope.benchmarks import linear, lw_nl
from scope.estimators import _solve, decompose, gaussian_target

from .common import excess_risk, ramp_data, write_csv

P, REPS = 30, 600
SIZES = (20, 50)
GRID = np.unique(
    np.r_[
        np.geomspace(1.0e-5, 1.0, 161),
        np.arange(1.0, 401.0, 0.25),
        np.arange(405.0, 2001.0, 5.0),
    ]
)


@njit(cache=True, parallel=True)
def sweep(b, diag, r, pop, omega, radii):
    """Hold each sample and its corrected target fixed along the entire path."""
    risks = np.empty((len(b), len(radii)))
    for j in prange(len(b)):
        y = b[j] / r[j]
        for i, rho in enumerate(radii):
            a = r[j] * _solve(y, rho / r[j], 0)[0]
            risks[j, i] = excess_risk(a, diag[j], pop, omega)
    return risks


def profile(n):
    spectra = np.empty((REPS, P))
    diag = np.empty_like(spectra)
    targets = np.empty(REPS)
    baseline = np.empty((REPS, 2))
    for j in range(REPS):
        pop, x, _ = ramp_data(P, n, j)
        omega = P / (pop @ pop)
        b, v, _, m = decompose(x)
        spectra[j] = b
        diag[j] = (v * v).T @ pop
        targets[j] = gaussian_target(b, m)
        baseline[j] = [excess_risk(a, diag[j], pop, omega) for a in (linear(b, x), lw_nl(b, m))]
    references = dict(zip(("LW-L", "LW-NL"), baseline.mean(axis=0), strict=True))

    def evaluate(radii):
        return sweep(spectra, diag, targets, pop, omega, np.asarray(radii, dtype=float)).mean(
            axis=0
        )

    def risk(rho):
        return evaluate([rho])[0]

    values = evaluate(GRID)
    i = values.argmin()
    if i == 0 or i == len(GRID) - 1:
        raise ArithmeticError("The search interval does not bracket an interior minimum")
    optimum = minimize_scalar(
        risk, bounds=(GRID[i - 1], GRID[i + 1]), method="bounded", options={"xatol": 1.0e-6}
    )
    level = min(references.values())
    if not optimum.success or not optimum.fun < level < min(values[0], values[-1]):
        raise ArithmeticError("Cannot bracket both intersections with the better benchmark")

    def difference(rho):
        return risk(rho) - level

    left = brentq(difference, GRID[0], optimum.x, xtol=1.0e-8)
    right = brentq(difference, optimum.x, GRID[-1], xtol=1.0e-8)
    extra = np.setdiff1d([left, optimum.x, right], GRID)
    all_radii = np.r_[GRID, extra]
    order = np.argsort(all_radii)
    grid = all_radii[order]
    means = np.r_[values, evaluate(extra)][order]
    if not np.array_equal(means < level - 1e-10, (grid > left) & (grid < right)):
        raise ArithmeticError("Expected one connected interval of improvement")
    return {
        "rho": grid,
        "risk": means,
        "baselines": references,
        "minimizer": optimum.x,
        "min_error": optimum.fun,
        "left": left,
        "right": right,
    }


def run(folder, jobs):
    from .plots import sensitivity

    set_num_threads(min(jobs, config.NUMBA_NUM_THREADS))
    results = {n: profile(n) for n in SIZES}
    rows = []
    for n, d in results.items():
        rho = d["minimizer"]
        rows.append(
            (
                n,
                rho,
                d["min_error"],
                d["left"],
                d["right"],
                100 * d["left"] / rho,
                100 * d["right"] / rho,
            )
        )
        write_csv(
            folder / f"figure4_n{n}.csv",
            ("rho", "W-SCOPE", "LW-L", "LW-NL"),
            (
                (r, value, *d["baselines"].values())
                for r, value in zip(d["rho"], d["risk"], strict=True)
            ),
        )
    write_csv(
        folder / "figure4_intervals.csv",
        ("n", "rho_min", "min_risk", "lower", "upper", "lower_pct", "upper_pct"),
        rows,
    )
    sensitivity(folder, results)

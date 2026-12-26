"""Shared sampling, evaluation and output helpers."""

import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from scope.estimators import plugin_radii, shrink

SCOPE_METHODS = ("KL-SCOPE", "W-SCOPE", "SS-SCOPE", "WF-SCOPE")
BASELINES = ("Sample", "LW-L", "LW-NL", "LW-Q", "W-DRCOE", "WISE")


def ramp_data(p, n, rep):
    """Gaussian data and a separate random stream for the validation folds."""
    seed = [910377, p, n, 10, rep, 1]
    pop = np.arange(1.0, p + 1)
    x = np.random.default_rng(seed).standard_normal((n, p)) * np.sqrt(pop)
    return pop, x, np.random.default_rng(seed + [1])


def plugin_fits(b, n, corrected_target=None):
    radii = plugin_radii(b, n, corrected_target)
    return {key + "-SCOPE": shrink(b, rho, key, corrected_target) for key, rho in radii.items()}


@njit(cache=True)
def excess_risk(a, d, pop, omega):
    """Combined Stein–Frobenius excess risk per dimension in the fitted basis.

    The diagonal d of V' Sigma_0 V is paired with a in the same order.
    Only log det(Sigma_0) and ||Sigma_0||_F use the population eigenvalues.
    """
    stein = 0.0
    fro = 0.0
    for i in range(len(a)):
        if a[i] <= 0:
            raise ArithmeticError("Singular covariance estimate")
        stein += d[i] / a[i] - 1.0 + np.log(a[i]) - np.log(pop[i])
        fro += a[i] * a[i] + pop[i] * pop[i] - 2.0 * a[i] * d[i]
    return (stein + 0.5 * omega * fro) / len(a)


def parallel(function, tasks, jobs):
    """Preserve task order and limit each worker to one BLAS thread."""
    tasks = list(tasks)
    if jobs == 1:
        return list(map(function, tasks))
    with ProcessPoolExecutor(
        min(jobs, len(tasks)), mp_context=get_context("spawn"), initializer=_limit_blas
    ) as pool:
        return list(pool.map(function, tasks))


def _limit_blas():
    threadpool_limits(1, user_api="blas")


def write_csv(file, header, rows):
    with file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

"""Cross-validation for W-SCOPE, WISE and W-DRCOE.

A candidate alpha indexes the fitted spectrum at inverse multiplier
z = alpha*p/m on m training degrees of freedom. The corresponding radius
is the Wasserstein divergence attained on that training sample.
"""

import math

import numpy as np
from numba import njit

from .estimators import _dual, decompose, gaussian_target

METHODS = ("W-SCOPE", "WISE", "W-DRCOE")


@njit(cache=True)
def _path(b, z, method):
    a = np.empty((len(z), len(b)))
    rho = np.empty(len(z))
    for j, t in enumerate(z):
        if method == 0:
            rho[j] = _dual(b, 1.0 / t if t > 0 else np.inf, 0, a[j])
            continue
        total = 0.0
        for i, x in enumerate(b):
            if t == 0:
                a[j, i] = x
                continue
            y = math.sqrt(x)
            if method == 1:  # WISE, expressed in covariance units: u(u-y)=t.
                u = 0.5 * (y + math.sqrt(x + 4 * t))
            else:  # W-DRCOE: solve u + t u^3 = y using hyperbolic functions.
                scale = math.sqrt(3 * t)
                u = 2 * math.sinh(math.asinh(1.5 * scale * y) / 3) / scale
            a[j, i] = u * u
            total += (u - y) ** 2
        rho[j] = total
    return a, rho


def path(b, z, method, target=None):
    """Return covariance eigenvalues and achieved divergence at each z."""
    b = np.asarray(b, dtype=float)
    if b.ndim != 1 or not b.size or not np.isfinite(b).all() or b.min() < 0:
        raise ValueError("Expected nonnegative finite nominal eigenvalues")
    z = np.atleast_1d(np.asarray(z, dtype=float))
    r = target if method == "W-SCOPE" else b.mean()
    if r is None or not np.isfinite(r) or r <= 0:
        raise ValueError("A positive scale is required")
    if z.ndim != 1 or np.any(np.isnan(z)) or np.any(z < 0):
        raise ValueError("Invalid path parameter")
    if method != "W-SCOPE" and not np.isfinite(z).all():
        raise ValueError("Only W-SCOPE includes the scalar endpoint")
    a, rho = _path(b / r, z, METHODS.index(method))
    return a * r, rho * r


def validation_loss(a, d, omega, covariance_only=False):
    """Validation loss per dimension, omitting terms common to all candidates.

    d contains the diagonal of the validation second moment expressed
    in the training eigenbasis.
    """
    fro = 0.5 * np.mean(a * (a - 2 * d), axis=-1)
    if covariance_only:
        return fro
    if np.any(a <= 0):
        raise ValueError("The validation precision must be well defined")
    return np.mean(d / a + np.log(a), axis=-1) + omega * fro


def select_coefficients(x, folds, *, centered=False):
    """Choose an alpha for each estimator separately using common folds.

    Synthetic data use the Gaussian target and combined loss. RX uses
    spatial folds and Gaussian validation loss, with centering on training data.
    """
    n, p = x.shape
    grid = 2.0 ** np.linspace(-22.0, 8.0, 121)
    if centered:
        grid = np.r_[0.0, 2.0 ** np.arange(-64.0, -22.0, 0.25), grid]
        grids = {"WISE": grid, "W-DRCOE": grid}
    else:
        grids = {"WISE": grid, "W-SCOPE": np.r_[grid, np.inf]}
        if n >= p:
            grids["W-DRCOE"] = grid
    losses = {key: np.zeros_like(g) for key, g in grids.items()}
    for ids in folds:
        keep = np.ones(n, bool)
        keep[ids] = False
        b, v, _, m = decompose(x[keep], centered)
        r = None if centered else gaussian_target(b, m)
        held = x[ids] - x[keep].mean(0) if centered else x[ids]
        d = np.mean((held @ v) ** 2, axis=0)
        for name, g in grids.items():
            a, _ = path(b, g * p / m, name, r)
            # At n=p, W-DRCOE retains the null space on training folds.
            # Score its covariance component only, then refit on all observations.
            covariance_only = name == "W-DRCOE" and m < p
            losses[name] += len(ids) * validation_loss(
                a, d, 0.0 if centered else 1.0 / r**2, covariance_only
            )
    if any(not np.isfinite(values).all() for values in losses.values()):
        raise ArithmeticError("Nonfinite cross-validation score")
    return {name: grids[name][values.argmin()] for name, values in losses.items()}


def refit(b, m, choices, target=None):
    return {
        method: path(b, [alpha * len(b) / m], method, target)[0][0]
        for method, alpha in choices.items()
    }

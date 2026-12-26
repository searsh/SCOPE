"""SCOPE eigenvalue maps and plug-in radii.

b is the ordered nominal spectrum. The target is r I, r = 1/sqrt(tau).
All public radii are divergences. The numerical solve uses units in which
the target is I and divides the radius by r**k (homogeneity degree k).
"""

import math

import numpy as np
from numba import njit

DIVERGENCES = ("W", "KL", "SS", "WF")
DEGREES = (1, 0, 0, 1)


def decompose(data, centered=False):
    """Return eigenvalues, eigenvectors, observations and degrees of freedom.

    Use known mean zero unless centered=True, in which case the returned
    observations are centered and the denominator is n-1.
    """
    x = np.asarray(data, dtype=float)
    n, p = x.shape
    if centered:
        x = x - x.mean(axis=0)
        n -= 1
    if n < 1 or p < 2:
        raise ValueError("Need positive degrees of freedom and p >= 2")
    b, v = np.linalg.eigh(x.T @ x / n)
    nullity = max(p - n, 0)
    # Use a direct SVD if forming the cross product obscures a small mode.
    if not np.isfinite(b).all() or b[-1] <= 0:
        raise ValueError("The sample has no positive finite scale")
    if b[nullity] < 1.0e-9 * b[-1]:
        _, s, vt = np.linalg.svd(x, full_matrices=len(x) < p)
        b = np.zeros(p)
        b[nullity:] = s[: p - nullity][::-1] ** 2 / n
        v = vt[::-1].T
        if s[p - nullity - 1] <= max(x.shape) * np.finfo(float).eps * s[0]:
            raise ArithmeticError("Unexpected rank deficiency")
    b[:nullity] = 0.0
    return b, v, x, n


def gaussian_target(b, m):
    """Return the scale r of the target r I from Section 5.2.

    b contains the nominal eigenvalues and m is the covariance degrees
    of freedom. The moment correction is applied to r squared.
    """
    b = np.asarray(b, dtype=float)
    if not np.isfinite(m) or m <= 1:
        raise ValueError("The Gaussian moment correction requires m > 1")
    if b.ndim != 1 or not b.size or not np.isfinite(b).all() or b.max() <= 0:
        raise ValueError("Expected a finite spectrum with positive scale")
    p = len(b)
    if b.min() < -p * np.finfo(float).eps * b.max():
        raise ValueError("The nominal covariance must be positive semidefinite")
    estimate = (m * m * (b @ b) - m * b.sum() ** 2) / (p * (m - 1) * (m + 2))
    return np.sqrt(max(b.mean() ** 2, estimate))


def plugin_radii(b, n, target=None):
    """Corollary 2. Return all four absolute radii, including the 1/n² factor.

    The default target is the sample RMS eigenvalue. When a corrected
    target is supplied, replace tau throughout each expression.
    """
    b = np.asarray(b, dtype=float)
    if not np.isfinite(n) or n <= 0:
        raise ValueError("Expected a finite positive sample size")
    if b.ndim != 1 or not b.size or not np.isfinite(b).all() or b.min() <= 0:
        raise ValueError("Plug-in radii require a positive spectrum and sample size")
    if np.ptp(b) == 0:
        raise ValueError("The plug-in constants require a nonspherical covariance")
    p = len(b)
    if target is not None:
        if not np.isfinite(target) or target <= 0:
            raise ValueError("The target must be positive and finite")
        tau = 1 / target**2
        inv = 1 / b
        d = 1 - tau * b**2
        inv2 = inv @ inv
        m = w_coefficients(b)
        u = inv - tau * b
        if min(abs(inv2 - p * tau), abs(m @ u), abs(np.sum(u))) == 0:
            raise ValueError("The fitted target makes a radius denominator zero")
        kl = ((p + 1) * inv2 / (2 * n * (inv2 - p * tau))) ** 2 * (d @ d)
        q = np.sum(d * d * inv) / n**2
        w = q * ((m @ m) / (m @ u)) ** 2
        wf = q * (p * (p + 1) / np.sum(u)) ** 2
        return {"W": w, "KL": kl, "SS": kl / 2, "WF": wf}

    r = np.sqrt((b @ b) / p)
    y = b / r
    d = (1 - y) * (1 + y)
    inv2 = np.sum(y**-2)
    # sum(d)=0. Centering the second factor avoids cancellation near sphericity.
    ratio = inv2 / np.dot(d, (1 / y - 1) * (1 / y + 1))
    kl = (0.5 * (p + 1) / n * ratio) ** 2 * np.dot(d, d)
    m = w_coefficients(y)
    q = r * np.dot(d, d / y) / n**2
    w = q * ((m @ m) / np.dot(d, m / y - m.mean())) ** 2
    wf = q * (p * (p + 1) / np.dot(d, 1 / y - 1)) ** 2
    return {"W": w, "KL": kl, "SS": 0.5 * kl, "WF": wf}


@njit(cache=True)
def w_coefficients(b):
    """Wasserstein coefficients. The diagonal summand contributes another 1/8."""
    out = np.full(len(b), 0.125)
    for i, bi in enumerate(b):
        for bj in b:
            out[i] += 0.5 * (bj / (bi + bj)) ** 2
    return out


@njit(cache=True)
def _wasserstein_map(b, gamma):
    nominal = math.sqrt(b)
    zero_root = 1.0 / math.sqrt(math.hypot(0.5 * gamma, 1.0) + 0.5 * gamma)
    if b == 0.0:
        return zero_root * zero_root
    lo = min(nominal, 1.0)
    hi = max(nominal, 1.0)
    root = max(nominal, zero_root)
    # In sqrt-eigenvalue coordinates this derivative of the objective is monotone.
    for _ in range(80):
        root_sq = root * root
        residual = (root_sq - 1.0) * (root_sq + 1.0) / root + gamma * (root - nominal)
        derivative = 3.0 * root_sq + 1.0 / root_sq + gamma
        step = residual / derivative
        if abs(step) <= 2e-15 * root:
            return root_sq
        if residual > 0.0:
            hi = root
        else:
            lo = root
        new_root = root - step
        root = new_root if lo < new_root < hi else 0.5 * (lo + hi)
    raise ArithmeticError("W-SCOPE eigenvalue solve failed to converge")


@njit(cache=True)
def _symmetrized_stein_map(b, gamma):
    lo = min(b, 1.0)
    hi = max(b, 1.0)
    root = b
    for _ in range(80):
        residual = (root - 1.0) * (root + 1.0)
        residual += 0.5 * gamma * (root - b) * (1.0 / b + 1.0 / root)
        derivative = 2.0 * root + 0.5 * gamma * (1.0 / b + b / (root * root))
        step = residual / derivative
        if abs(step) <= 2e-15 * root:
            return root
        if residual > 0.0:
            hi = root
        else:
            lo = root
        new_root = root - step
        root = new_root if lo < new_root < hi else 0.5 * (lo + hi)
    raise ArithmeticError("SS-SCOPE eigenvalue solve failed to converge")


@njit(cache=True)
def _divergence(a, b, k):
    if k == 0:
        return (math.sqrt(a) - math.sqrt(b)) ** 2
    if k == 1:
        t = (a - b) / b
        if abs(t) < 1e-4:
            return 0.5 * t * t * (0.5 - t / 3.0 + t**2 / 4.0 - t**3 / 5.0)
        return 0.5 * (t - math.log(a / b))
    if k == 2:
        return 0.5 * (a - b) ** 2 / (a * b)
    if k == 3:
        return (a - b) ** 2 / b
    raise ValueError("Unknown divergence")


@njit(cache=True)
def _map(b, g, k):
    # Unit shrinkage target. The KKT equation is 1/a - a = g*d_1(a,b).
    if g == 0.0:
        return 1.0
    if math.isinf(g):
        return b
    if k == 0:
        return _wasserstein_map(b, g)
    if k == 1:
        w = g / (g + 2.0)
        return 2.0 * b / (w + math.sqrt(w * w + 8.0 * b * b / (g + 2.0)))
    if k == 2:
        return _symmetrized_stein_map(b, g)
    if k == 3:
        return (g * b + math.sqrt((g * b) ** 2 + b * (b + 2.0 * g))) / (b + 2.0 * g)
    raise ValueError("Unknown divergence")


@njit(cache=True)
def _dual(b, g, k, a):
    total = 0.0
    for i, x in enumerate(b):
        a[i] = _map(x, g, k)
        total += _divergence(a[i], x, k)
    return total


@njit(cache=True)
def _solve(b, rho, k):
    a = np.empty_like(b)
    if rho == 0.0:
        return b.copy(), np.inf
    if rho >= _dual(b, 0.0, k, a):
        return a, 0.0
    lo, hi = 0.0, 1.0
    while _dual(b, hi, k, a) > rho:
        lo = hi
        hi *= 2.0
        if not math.isfinite(hi):
            raise ArithmeticError("Could not bracket the dual multiplier")
    for _ in range(140):
        g = (lo + hi) / 2
        rad = _dual(b, g, k, a)
        if rad > rho:
            lo = g
        else:
            hi = g
        if hi - lo <= 1.0e-11 * hi:
            _dual(b, hi, k, a)
            return a, hi
    raise ArithmeticError("Failed to bracket dual variable")


def shrink(b, rho, method="W", target=None):
    """Solve for the covariance spectrum at absolute radius rho.

    Set target to the positive scalar r in r I, or omit it for the sample
    RMS target. The eigenvalue order follows the order of the input b.
    """
    b = np.asarray(b, dtype=float)
    k = DIVERGENCES.index(method)
    if (
        b.ndim != 1
        or b.size == 0
        or not np.isfinite(b).all()
        or np.min(b) < 0
        or np.isnan(rho)
        or rho < 0
    ):
        raise ValueError("Invalid nominal or radius")
    if k in (1, 2, 3) and b.min() <= 0:
        raise ValueError("Positive nominal required")
    r = np.sqrt(np.mean(b * b)) if target is None else target
    if r <= 0.0 or not np.isfinite(r):
        raise ValueError("Invalid target")
    a, _ = _solve(b / r, rho / r ** DEGREES[k], k)
    return a * r


def estimate(nominal, rho, tau, method="W"):
    """Return (covariance, precision) from a nominal matrix, radius and weight.

    W admits singular nominal matrices for a positive radius. KL, SS and
    WF require a positive definite nominal. Both estimates use one eigenbasis.
    """
    matrix = np.asarray(nominal, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError("Expected a nonempty square matrix")
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
        raise ValueError("The nominal covariance must be finite and symmetric")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be positive and finite")
    b, v = np.linalg.eigh((matrix + matrix.T) / 2)
    tol = len(b) * np.finfo(float).eps * np.max(np.abs(b))
    if b[0] < -tol:
        raise ValueError("The nominal covariance must be positive semidefinite")
    if method != "W" and b[0] <= tol:
        raise ValueError("This divergence requires a positive definite nominal")
    b[b <= tol] = 0
    a = shrink(b, rho, method, 1 / np.sqrt(tau))
    if not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("The fitted matrix is singular. Use a positive Wasserstein radius.")
    return (v * a) @ v.T, (v * (1 / a)) @ v.T

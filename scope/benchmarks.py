"""Covariance benchmarks, in the eigenbasis of the nominal matrix."""

import math

import numpy as np
from numba import njit


def lw_intensity(b, x):
    """Empirical linear shrinkage, Step 3 of the proof of Thm 7."""
    n = len(x)
    row_sq = np.einsum("ij,ij->i", x, x)
    # On centered data use the ML normalisation for intensity only.
    b = b * (row_sq.sum() / (n * b.sum()))
    scatter = np.dot(row_sq, row_sq) - n * (b @ b)
    den = n**2 * np.sum((b - b.mean()) ** 2)
    return float(np.clip(scatter / den, 0.0, 1.0)) if den > 0.0 else 1.0


@njit(cache=True)
def _lw_kernel(t):
    """Epanechnikov Hilbert transform, scaled by pi, stable when |t| is large."""
    s = t / math.sqrt(5.0)
    if abs(s) > 20.0:
        u = 1.0 / s
        return (
            -3.0
            / math.sqrt(5.0)
            * u
            * (1 / 3 + u * u * (1 / 15 + u * u * (1 / 35 + u * u * (1 / 63 + u * u / 99))))
        )
    v = 0.0 if abs(s) == 1.0 else (1.0 - s * s) * math.log(abs((1.0 - s) / (1.0 + s)))
    return 0.75 / math.sqrt(5.0) * (-2.0 * s + v)


@njit(cache=True)
def lw_nl(b, n):
    """Analytical nonlinear shrinkage, including the null space."""
    p = b.size
    c = p / n
    m = min(n, p)
    positive = b[p - m :]
    if positive[0] <= 0.0:
        raise ValueError("Unexpected nullity for LW-NL")
    h = n ** (-1 / 3)
    if n < p and h * math.sqrt(5.0) >= 1.0:
        raise ValueError("Bandwidth too large for the null-space formula")
    a = np.empty_like(b)
    if n < p:
        a[: p - m] = h / ((c - 1.0) * _lw_kernel(-1.0 / h) * np.mean(1.0 / positive))
    for i, x in enumerate(positive):
        f, g = 0.0, 0.0
        for y in positive:
            z = (x - y) / (h * y)
            f += max(1.0 - 0.2 * z * z, 0.0) / y
            g += _lw_kernel(z) / y
        f *= 0.75 * math.pi / math.sqrt(5.0) / (m * h)
        g /= m * h
        if n < p:
            a[p - m + i] = 1.0 / (x * (f * f + g * g))
        else:
            a[i] = x / ((c * x * f) ** 2 + (1.0 - c - c * x * g) ** 2)
    return a


@njit(cache=True)
def qis(b, n):
    """Quadratic-inverse shrinkage, Ledoit & Wolf, trace normalised.

    Evaluate the real and imaginary parts of 1/(1 - lambda_j/lambda_i - i*h)
    in sample-eigenvalue units. Use the nonzero sample eigenvalues.
    """
    p = len(b)
    m, c = min(p, n), p / n
    h = (min(c, 1.0 / c) ** 2 / p) ** 0.35
    positive = b[p - m :]
    a = np.empty_like(b)
    if p > n:
        a[: p - n] = 1.0 / ((c - 1.0) * np.mean(1.0 / positive))
    for i, x in enumerate(positive):
        re, im = 0.0, 0.0
        for y in positive:
            d = 1.0 - y / x
            w = 1.0 / (d * d + h * h)
            re += d * w
            im += h * w
        scale = min(1.0, c)
        a[p - m + i] = x / ((1.0 - scale + scale * re / m) ** 2 + (scale * im / m) ** 2)
    return a * (np.sum(b) / np.sum(a))


def linear(b, x):
    """Ledoit–Wolf linear shrinkage toward the average sample eigenvalue."""
    t = lw_intensity(b, x)
    return (1 - t) * b + t * b.mean()


def ledoit_wolf(b, x, m):
    return {"LW-L": linear(b, x), "LW-NL": lw_nl(b, m), "LW-Q": qis(b, m)}

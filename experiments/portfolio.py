"""Section 5.6. Long-only minimum-variance portfolios (Table 7)."""

import csv

import numpy as np
from numba import njit
from scipy.optimize import nnls

from scope.benchmarks import ledoit_wolf
from scope.estimators import decompose, gaussian_target
from scope.validation import path, refit

from .common import BASELINES, SCOPE_METHODS, plugin_fits
from .tables import save_table

WINDOW = 60
GRID = np.r_[0.0, 2.0 ** np.arange(-24.0, 12.01, 0.5)]
KEYS = ("WISE", "W-DRCOE")
METHODS = (*BASELINES, *SCOPE_METHODS)
FILE = "49_Industry_Portfolios_Wout_Div.csv"


def read_data(filename):
    """Value series expressed in monthly percentage points in the input file."""
    with filename.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        assets = [name.strip() for name in next(reader)[1:]]
        dates, values = [], []
        for row in reader:
            dates.append(int(row[0]))
            values.append([float(x) for x in row[1:]])
    expected = [(1986 + i // 12) * 100 + i % 12 + 1 for i in range(476)]
    returns = np.array(values)
    if dates != expected or len(set(assets)) != 49 or returns.shape != (len(expected), 49):
        raise ValueError("Expected all 49 industries for 198601 through 202508")
    if not np.isfinite(returns).all() or np.any(returns <= -99.0):
        raise ValueError("Missing return in the input panel")
    return returns / 100.0


@njit(cache=True)
def solve_path(v, spectra):
    """Active sets for min y'Qy/2-1'y with y>=0. No inverse of Q or ridge."""
    count, p = spectra.shape
    out = np.zeros((count, p))
    err = 0.0
    active = np.zeros(p, dtype=np.bool_)
    for j in range(count):
        q = (v * (spectra[j] / spectra[j].mean())) @ v.T
        if j == 0:
            active[np.argmin(np.diag(q))] = True
        y = out[j]
        for _ in range(10 * p):
            idx = np.flatnonzero(active)
            if len(idx) == 0:
                raise ValueError("Empty working set")
            lhs = np.empty((len(idx), len(idx)))
            for h, ih in enumerate(idx):
                for k, ik in enumerate(idx):
                    lhs[h, k] = q[ih, ik]
            u = np.linalg.solve(lhs, np.ones(len(idx)))
            if np.min(u) <= 0.0:
                frac = 1.0
                remove = -1
                for k, ik in enumerate(idx):
                    if u[k] <= 0:
                        part = 0.0 if y[ik] == 0 else y[ik] / (y[ik] - u[k])
                        if part <= frac:
                            frac, remove = part, ik
                for k, ik in enumerate(idx):
                    y[ik] = max(0.0, (1.0 - frac) * y[ik] + frac * u[k])
                y[remove] = 0.0
                active[remove] = False
                continue
            y[idx] = u
            marg = q @ y
            enter = np.argmin(marg)
            if marg[enter] >= 1.0 - 1.0e-11:
                break
            if active[enter]:
                raise ValueError("Unstable active set in portfolio calibration")
            active[enter] = True
        else:
            raise ValueError("Portfolio calibration did not converge")
        y /= y.sum()
        d = q @ y
        value = y @ d
        if value <= 0.0:
            raise ValueError("Nonpositive portfolio variance")
        ratio = d / value
        e = max(abs(y.sum() - 1.0), -y.min(), 1 - ratio.min(), np.max(np.abs(y * (ratio - 1))))
        if not np.isfinite(e) or e > 1.0e-7:
            raise ArithmeticError("Portfolio calibration failed the optimality check")
        err = max(err, e)
    return out, err


def min_variance(v, a):
    """Minimize y'Sy/2 - 1'y on the nonnegative orthant. Normalize the NNLS solution."""
    # The matrix B=diag(sqrt(a)) v' has B'B=S and B'b=ones.
    root = np.sqrt(a)
    y, _ = nnls(root[:, None] * v.T, v.sum(axis=0) / root, maxiter=20 * len(a))
    w = y / y.sum()
    marginal = v @ (a * (v.T @ w))
    ratio = marginal / (w @ marginal)
    err = max(abs(w.sum() - 1.0), -w.min(), 1.0 - ratio.min(), np.abs(w * (ratio - 1.0)).max())
    if not np.isfinite(err) or err > 1.0e-7:
        raise ArithmeticError(f"Portfolio KKT residual {err}")
    return w, err


def calibrate(initial):
    """Tune each benchmark once on five calendar-year blocks of the initial window."""
    length, p = initial.shape
    if length != WINDOW:
        raise ValueError("Expected 60 initial months")
    held_out = np.empty((len(KEYS), len(GRID), length))
    for test in np.array_split(np.arange(length), 5):
        train = np.ones(length, bool)
        train[test] = False
        b, v, _, m = decompose(initial[train], centered=True)
        for i, name in enumerate(KEYS):
            spectra, _ = path(b, GRID * p / m, name)
            # The training covariances are singular. The long-only QP does
            # not require an inverse of the entire covariance matrix.
            weights, _ = solve_path(np.ascontiguousarray(v), spectra)
            held_out[i][:, test] = weights @ initial[test].T
    volatility = held_out.std(axis=2, ddof=1)
    return dict(zip(KEYS, GRID[volatility.argmin(axis=1)], strict=True))


def allocations(history, choices):
    """Refit using the preceding window. Each column contains one portfolio."""
    b, v, xc, m = decompose(history, centered=True)
    r = gaussian_target(b, m)
    # Use 59 degrees of freedom in the target correction and n=60 in the radius.
    fits = {
        "Sample": b,
        **ledoit_wolf(b, xc, m),
        **refit(b, m, choices),
        **plugin_fits(b, len(history), r),
    }
    return np.column_stack([min_variance(v, fits[name])[0] for name in METHODS])


def run(folder, data):
    x = read_data(data / FILE)
    choices = calibrate(x[:WINDOW])
    returns = []
    for i in range(WINDOW, len(x)):
        w = allocations(x[i - WINDOW : i], choices)
        returns.append(x[i] @ w)
    rows = []
    for method, r in zip(METHODS, np.array(returns).T, strict=True):
        mean = r.mean()
        sharpe = np.sqrt(12) * mean / r.std(ddof=1)
        rows.append((method, 1200 * mean, sharpe, 100 * (np.prod(1 + r) - 1)))
    save_table(
        folder,
        "7",
        ("Estimator",),
        ("Annualized Mean Return (%)", "Sharpe Ratio", "Cumulative Return (%)"),
        rows,
        maximize=True,
        digits=[2, 4, 2],
    )

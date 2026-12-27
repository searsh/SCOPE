"""A/B metric learning. Distinguish A/B experiments from A/A experiments by AUC."""

import numpy as np
from scipy.stats import rankdata

from scope.benchmarks import ledoit_wolf
from scope.estimators import decompose, gaussian_target
from scope.validation import path

from .common import BASELINES, SCOPE_METHODS, parallel, plugin_fits
from .portfolio import GRID
from .tables import save_table

P, K, REPS = 50, 10, 400
SIZES = (55, 60, 70, 100, 120)
N_AB, N_AA, N_TEST = 120, 80, 200
SEED = 18057
METHODS = (*BASELINES, *SCOPE_METHODS)
TUNED = ("W-DRCOE", "WISE")
FIXED = tuple(name for name in METHODS if name not in TUNED)


def population(rng):
    """Cholesky factor of a random covariance with unit Frobenius norm."""
    g = rng.standard_normal((P, 2 * P))
    s = g @ g.T
    return np.linalg.cholesky(s / np.linalg.norm(s, "fro"))


def fit_arm(x):
    """Covariance matrices for the fixed fits, then for each calibration path."""
    n, p = x.shape
    b, v, xc, m = decompose(x, centered=True)
    # Centering costs one degree of freedom. The radius uses the group size n.
    r = gaussian_target(b, m)
    fits = {"Sample": b, **ledoit_wolf(b, xc, m), **plugin_fits(b, n, r)}
    spectra = np.vstack(
        [
            *(fits[name] for name in FIXED),
            *(path(b, GRID * p / m, name)[0] for name in TUNED),
        ]
    )
    if not np.isfinite(spectra).all() or spectra.min() <= 0:
        raise ArithmeticError("Invalid fitted covariance spectrum")
    matrices = (v[None, :, :] * spectra[:, None, :]) @ v.T
    matrices[0] = xc.T @ xc / m
    return matrices


def fit_pair(x, y):
    """Unit directions, treatment minus control mean and sample covariance sum."""
    diff = y.mean(axis=0) - x.mean(axis=0)
    cov = fit_arm(x)
    cov += fit_arm(y)
    rhs = np.broadcast_to(diff[:, None], (len(cov), len(diff), 1))
    solutions = np.linalg.solve(cov, rhs)[..., 0]
    norms = np.linalg.norm(solutions, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or norms.min() <= 0:
        raise ArithmeticError("Invalid training direction")
    return solutions / norms, diff, cov[0].copy()


def cv_scores(unit, diff, cov, n):
    """Hold out whole experiments and average the signed validation z-scores."""
    scores = np.empty(unit.shape[:2])
    for ids in np.split(np.arange(len(unit)), 5):
        keep = np.ones(len(unit), dtype=bool)
        keep[ids] = False
        # Each direction in unit was fitted independently on a single training pair.
        w = unit[keep].mean(axis=0).T
        variance = np.sum(w * (cov[ids] @ w), axis=1) / n
        if np.any(variance <= 0):
            raise ArithmeticError("Invalid validation variance")
        scores[ids] = (diff[ids] @ w) / np.sqrt(variance)
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite validation score")
    return scores.mean(axis=0)


def learn(pairs, n):
    """Choose one coefficient per tuned method and average over all training pairs."""
    unit, diff, cov = (np.stack(field) for field in zip(*pairs, strict=True))
    fixed = unit[:, : len(FIXED)]
    paths = unit[:, len(FIXED) :]
    w = dict(zip(FIXED, fixed.mean(axis=0), strict=True))
    scores = cv_scores(paths, diff, cov, n).reshape(len(TUNED), len(GRID))
    choices = scores.argmax(axis=1)
    for i, name in enumerate(TUNED):
        w[name] = paths[:, i * len(GRID) + choices[i]].mean(axis=0)
    return np.column_stack([w[name] for name in METHODS]), GRID[choices]


def evaluate(rng, la, lb, shift, w):
    """Project the same fresh test pairs onto every learned direction."""
    shape = (N_AB + N_AA, N_TEST, P)
    x = rng.standard_normal(shape) @ (la.T @ w)
    noise = rng.standard_normal(shape)
    y = np.concatenate(
        (
            noise[:N_AB] @ (lb.T @ w) + shift @ w,
            noise[N_AB:] @ (la.T @ w),
        )
    )
    z = (y.mean(axis=1) - x.mean(axis=1)) / np.sqrt(
        (x.var(axis=1, ddof=1) + y.var(axis=1, ddof=1)) / N_TEST
    )
    if not np.isfinite(z).all():
        raise ArithmeticError("Invalid test score")
    # Rank-sum AUC with half credit for ties. Positive pairs occupy the first N_AB rows.
    ranks = rankdata(z, axis=0, method="average")
    return (ranks[:N_AB].sum(axis=0) - N_AB * (N_AB + 1) / 2) / (N_AB * N_AA)


def simulate(task):
    n, rep = task
    rng = np.random.default_rng([SEED, n, rep])
    la, lb = population(rng), population(rng)
    shift = rng.standard_normal(P) / 90
    # The simulation reserves 200*n*p normal draws before the test block.
    # Use only the first 2*K groups, in alternating control and treatment order.
    draws = rng.standard_normal((200, n, P))[: 2 * K]
    pairs = [fit_pair(x @ la.T, y @ lb.T + shift) for x, y in draws.reshape(K, 2, n, P)]
    w, _ = learn(pairs, n)
    return evaluate(rng, la, lb, shift, w)


def run(folder, jobs):
    tasks = [(n, rep) for n in SIZES for rep in range(REPS)]
    values = np.array(parallel(simulate, tasks, jobs))
    by_size = values.reshape(len(SIZES), REPS, len(METHODS))
    rows = [
        (name, *(batch[:, i].mean() for batch in by_size)) for i, name in enumerate(METHODS)
    ]
    headers = tuple(f"n={n}" for n in SIZES)
    save_table(folder, "_ab", ("Estimator",), headers, rows, maximize=True)

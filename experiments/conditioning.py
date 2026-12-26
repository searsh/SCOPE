"""Section 5.3. Two-point population spectrum (Table 5 and Figure 3)."""

import numpy as np

from scope.benchmarks import linear
from scope.estimators import decompose

from .common import SCOPE_METHODS, excess_risk, parallel, plugin_fits
from .tables import save_table

P, N, REPS = 100, 300, 400
KAPPAS = tuple(4**i for i in range(9))
METHODS = ("LW-L", *SCOPE_METHODS)


def simulate(kappa):
    pop = np.repeat([1.0 / kappa, 1.0], P // 2)
    scores = []
    for rep in range(REPS):
        # Pair the Gaussian innovations across condition numbers.
        rng = np.random.default_rng([26121709, 0, 0, P, N, rep, 0])
        x = rng.standard_normal((N, P)) * np.sqrt(pop)
        b, v, _, _ = decompose(x)
        estimates = {"LW-L": linear(b, x), **plugin_fits(b, N)}
        d = (v * v).T @ pop
        scores.append([excess_risk(estimates[key], d, pop, 1.0) for key in METHODS])
    return np.mean(scores, axis=0)


def run(folder, jobs):
    from .plots import condition_number

    means = np.array(parallel(simulate, KAPPAS, jobs))
    rows = [(k, *values) for k, values in zip(KAPPAS, means, strict=True)]
    save_table(folder, "5", ("kappa",), METHODS, rows, digits=5)
    condition_number(folder, np.array(KAPPAS), dict(zip(METHODS, means.T, strict=True)))

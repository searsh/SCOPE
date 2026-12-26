"""Section 5.2. Five-fold calibration and paired Gaussian risk estimates."""

import numpy as np

from scope.benchmarks import ledoit_wolf
from scope.estimators import decompose, gaussian_target
from scope.validation import refit, select_coefficients

from .common import excess_risk, parallel, ramp_data
from .tables import save_table

SIZES = {
    150: (30, 50, 70, 90, 100, 120, 150, 200, 300),
    200: (40, 50, 80, 100, 120, 150, 200, 300, 400),
}
REPS = 600
METHODS = ("LW-L", "LW-NL", "LW-Q", "WISE", "W-DRCOE", "W-SCOPE")


def simulate(p, n, rep):
    pop, x, fold_rng = ramp_data(p, n, rep)
    folds = np.array_split(fold_rng.permutation(n), 5)
    choices = select_coefficients(x, folds)
    b, v, data, m = decompose(x)
    estimates = ledoit_wolf(b, data, m)
    estimates.update(refit(b, m, choices, gaussian_target(b, m)))
    d = (v * v).T @ pop
    omega = 1.0 / np.mean(pop**2)
    return [
        excess_risk(estimates[key], d, pop, omega) if key in estimates else np.nan
        for key in METHODS
    ]


def _batch(task):
    p, n, start, stop = task
    return [simulate(p, n, j) for j in range(start, stop)]


def run(folder, jobs):
    cases = [(p, n) for p, sizes in SIZES.items() for n in sizes]
    tasks = [(p, n, j, min(j + 25, REPS)) for p, n in cases for j in range(0, REPS, 25)]
    raw = np.concatenate(parallel(_batch, tasks, jobs)).reshape(len(cases), REPS, len(METHODS))
    rows = []
    for (p, n), data in zip(cases, raw, strict=True):
        values = []
        for key, column in zip(METHODS, data.T, strict=True):
            if n < p and key == "W-DRCOE":
                if not np.isnan(column).all():
                    raise ArithmeticError("Expected a singular fit")
                values.append(None)
            else:
                if not np.isfinite(column).all():
                    raise ArithmeticError(f"Invalid risks for {key}")
                values.append(column.mean())
        rows.append((p, n, *values))
    save_table(folder, "4", ("p", "n"), METHODS, rows)

"""Section 5.5. RX scores for five hyperspectral scenes (Figure 5 and Table 6)."""

import numpy as np
from scipy.io import loadmat
from scipy.stats import rankdata

from scope.benchmarks import ledoit_wolf
from scope.estimators import decompose, gaussian_target
from scope.validation import refit, select_coefficients

from .common import BASELINES, SCOPE_METHODS, plugin_fits
from .tables import save_table

# Each tuple is (row start, row stop, column start, column stop).
# Zero based, exclusive stops. Scene IDs match the columns of Table 6.
CROPS = {
    "San Diego-I": (70, 90, 20, 40),
    "abu-urban-1": (25, 50, 25, 50),
    "HYDICE": (60, 80, 0, 50),
    "abu-beach-4": (65, 80, 0, 25),
    "SpecTIR": (135, 150, 105, 120),
}
METHODS = (*BASELINES, *SCOPE_METHODS)


def rx_scores(cube):
    """Fit each method on the full crop. Only the two DRO benchmarks use spatial CV."""
    height, width, p = cube.shape
    x = cube.reshape(height * width, p)
    row = np.repeat(np.arange(height), width)
    folds = [np.flatnonzero(np.isin(row, s)) for s in np.array_split(np.arange(height), 5)]
    choices = select_coefficients(x, folds, centered=True)
    b, v, xc, m = decompose(x, centered=True)
    r = gaussian_target(b, m)
    # The RX study uses the covariance degrees of freedom in the plug-in rule.
    fits = {
        "Sample": b,
        **ledoit_wolf(b, xc, m),
        **refit(b, m, choices),
        **plugin_fits(b, m, r),
    }
    projected = (xc @ v) ** 2
    if any(np.any(a <= 0) for a in fits.values()):
        raise ArithmeticError("The RX statistic requires an invertible estimate")
    return {key: projected @ (1 / a) for key, a in fits.items()}


def auc(labels, scores):
    """Area under the ROC curve via ranks, with half credit for ties."""
    positives = labels == 1
    count = int(positives.sum())
    if not 0 < count < len(labels) or not np.isfinite(scores).all():
        raise ValueError("AUC requires two classes and finite scores")
    return (rankdata(scores)[positives].sum() - count * (count + 1) / 2) / (
        count * (len(labels) - count)
    )


def run(folder, data):
    from .plots import scenes

    columns = []
    display = []
    for name, (top, bottom, left, right) in CROPS.items():
        content = loadmat(
            data / "hyperspectral" / (name + ".mat"), variable_names=["data", "map"]
        )
        cube = content["data"]
        mask = content["map"].squeeze()
        if cube.shape[:2] != mask.shape or not np.array_equal(np.unique(mask), [0, 1]):
            raise ValueError(f"Invalid cube or mask for {name}")
        window = np.s_[top:bottom, left:right]
        scores = rx_scores(cube[window].astype(float))
        labels = mask[window].ravel()
        columns.append([auc(labels, scores[key]) for key in METHODS])
        display.append((name, cube[:, :, [50, 30, 10]].astype(float), mask, CROPS[name]))
    scenes(folder, display)
    rows = [
        (name, *values, values.mean())
        for name, values in zip(METHODS, np.array(columns).T, strict=True)
    ]
    save_table(folder, "6", ("Estimator",), (*CROPS, "Mean"), rows, maximize=True)

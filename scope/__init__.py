"""Joint covariance and precision estimation by nonlinear eigenvalue shrinkage."""

from .estimators import estimate, gaussian_target, plugin_radii, shrink

__all__ = ["estimate", "gaussian_target", "plugin_radii", "shrink"]

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimands:
    squared_norm: np.ndarray
    trace: np.ndarray
    concentration: np.ndarray
    reinforcement: np.ndarray


def squared_norm(variances: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Compute the Squared Covariance Norm From Variances and Squared Correlations."""
    return np.einsum(
        "...i,...ij,...j->...", variances, kernel, variances, optimize=True
    )


def estimands(log_scales: np.ndarray, kernel: np.ndarray) -> Estimands:
    """Compute Covariance Functionals Along the Final Item Axis."""
    variances = np.exp(log_scales)
    norm = squared_norm(variances, kernel)
    trace = variances.sum(axis=-1)
    concentration = kernel.mean(axis=(-2, -1))
    reinforcement = norm / (trace**2 * concentration)
    return Estimands(norm, trace, concentration, reinforcement)


def group_covariance(weights: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Covariance sum_g w_g m_g m_g' of Group Means Along the Final Two Axes."""
    return np.einsum("...g,...gj,...gk->...jk", weights, means, means)


@dataclass(frozen=True)
class Split:
    between_share: np.ndarray
    within_share: np.ndarray
    cross_share: np.ndarray
    trace_share: np.ndarray
    alignment: np.ndarray
    """NaN where the within or between covariance vanishes."""


def split(covariance: np.ndarray, between: np.ndarray) -> Split:
    """Split the Squared Norm Into Within, Between, and Cross Shares.

    With W = Sigma - B, the squared norm is ||W||^2 + ||B||^2 + 2 tr(WB). The
    reported draws evaluate the same split from noisy estimates and correct it
    for bias.
    """
    within = covariance - between
    total, squared_between, squared_within = (
        np.einsum("...jk,...jk->...", m, m) for m in (covariance, between, within)
    )
    cross = np.einsum("...jk,...jk->...", within, between)
    product = squared_within * squared_between
    return Split(
        squared_between / total,
        squared_within / total,
        2 * cross / total,
        np.trace(between, axis1=-2, axis2=-1)
        / np.trace(covariance, axis1=-2, axis2=-1),
        np.divide(
            cross,
            np.sqrt(product),
            out=np.full_like(cross, np.nan),
            where=product > 0,
        ),
    )

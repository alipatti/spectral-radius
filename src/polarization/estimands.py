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


@dataclass(frozen=True)
class Split:
    between_share: np.ndarray
    alignment: np.ndarray


def split(covariance: np.ndarray, between: np.ndarray) -> Split:
    """Split a Covariance Into Between and Within Parts Along the Final Two Axes.

    These are plug-in values. The reported draws also remove the sampling noise
    that squaring noisy estimates adds.
    """
    within = covariance - between
    norms = np.linalg.norm(within, axis=(-2, -1)) * np.linalg.norm(
        between, axis=(-2, -1)
    )
    return Split(
        np.linalg.norm(between, axis=(-2, -1)) ** 2
        / np.linalg.norm(covariance, axis=(-2, -1)) ** 2,
        np.einsum("...jk,...jk->...", within, between) / norms,
    )

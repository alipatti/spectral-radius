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

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimands:
    squared_norm: np.ndarray
    trace: np.ndarray
    concentration: np.ndarray
    reinforcement: np.ndarray


def estimands(log_scales: np.ndarray, correlations: np.ndarray) -> Estimands:
    """Compute Covariance Functionals Along the Final Item Axis."""
    variances = np.exp(log_scales)
    kernel = np.square(correlations)
    squared_norm = np.einsum(
        "...i,...ij,...j->...", variances, kernel, variances, optimize=True
    )
    trace = variances.sum(axis=-1)
    concentration = kernel.mean(axis=(-2, -1))
    reinforcement = squared_norm / (trace**2 * concentration)
    return Estimands(squared_norm, trace, concentration, reinforcement)

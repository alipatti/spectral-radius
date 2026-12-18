from dataclasses import dataclass

import numpy as np
from loguru import logger

from polarization.data.survey import Survey
from polarization.estimators.correction import Correction
from polarization.estimators.first_stage import FirstStage, fit_first_stage
from polarization.estimators.walk import WalkModel, WalkPosterior, WalkPrior


@dataclass(frozen=True)
class TwoStageFit:
    """Store Both Stages in Year-Major, Alphabetical Item Order."""

    first_stage: FirstStage
    posterior: WalkPosterior | None
    min_eigenvalues: np.ndarray
    projection_distances: np.ndarray


def nearest_correlation(matrix: np.ndarray) -> np.ndarray:
    """Project a Symmetric Matrix Onto Correlation Matrices in Frobenius Norm."""
    matrix = np.asarray(matrix, dtype=np.float64)

    current = matrix
    correction = np.zeros_like(matrix)
    tolerance = 1e-13 * max(1, np.linalg.norm(matrix))

    for _ in range(1000):
        residual = current - correction
        values, vectors = np.linalg.eigh(residual)
        positive = (vectors * values.clip(min=0)) @ vectors.T
        correction = positive - residual
        current = positive.copy()
        np.fill_diagonal(current, 1)

        error = np.linalg.norm(current - positive)

        if error <= tolerance:
            # congruence restores the diagonal while preserving semidefiniteness
            sd = np.sqrt(positive.diagonal())
            return positive / np.outer(sd, sd)

    raise RuntimeError(
        f"Correlation Projection Failed to Converge (Residual {error:.6g})"
    )


def project_kernels(kernels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    minimum = np.linalg.eigvalsh(kernels)[:, 0]
    projected = kernels.astype(float, copy=True)
    for t in np.flatnonzero(minimum < 0):
        projected[t] = nearest_correlation(kernels[t])
    return projected, minimum, np.linalg.norm(projected - kernels, axis=(1, 2))


def fit_walk(
    first_stage: FirstStage,
    rng: np.random.Generator,
    *,
    hyper_draws: int = 4096,
) -> TwoStageFit:
    """Condition the Scale Walk on a Fitted First Stage."""
    projected, minimum, distances = project_kernels(
        np.stack([k.corrected(first_stage.correction) for k in first_stage.kernels])
    )
    prior = WalkPrior(first_stage.years, projected[:-1])
    model = WalkModel(prior, first_stage.scales)

    if not model.identified:
        logger.info("Unidentified Dispersion Posterior, Fitting Concentration Only")
        return TwoStageFit(first_stage, None, minimum, distances)

    return TwoStageFit(
        first_stage, model.posterior(rng, hyper_draws), minimum, distances
    )


def fit_two_stage(
    survey: Survey,
    rng: np.random.Generator,
    *,
    hyper_draws: int = 4096,
    correction: Correction = "iterated",
) -> TwoStageFit:
    """Fit the Two-Stage Estimator to a Balanced Survey."""
    return fit_walk(
        fit_first_stage(survey, correction=correction),
        rng,
        hyper_draws=hyper_draws,
    )

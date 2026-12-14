from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import polars as pl
from scipy.linalg import cho_solve, cholesky, eigh, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import multivariate_t


def nearest_correlation(matrix: np.ndarray) -> np.ndarray:
    """Project a Symmetric Matrix Onto Correlation Matrices in Frobenius Norm."""
    matrix = np.asarray(matrix, dtype=np.float64)

    if np.all(matrix.diagonal() == 1) and np.linalg.eigvalsh(matrix)[0] >= 0:
        return matrix.copy()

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


class WalkPrior:
    """Accumulate Gap-Weighted Kernels in Survey Order."""

    def __init__(self, years: np.ndarray, kernels: np.ndarray) -> None:
        gaps = np.diff(years)

        if np.any(gaps <= 0):
            raise ValueError("Supply Survey Years in Strictly Increasing Order")

        self.elapsed = np.asarray(years[1:] - years[0], dtype=float)
        self.n_items = kernels.shape[1]
        self.min_eigenvalues = np.linalg.eigvalsh(kernels)[:, 0]
        projected = kernels.astype(float, copy=True)

        for t in np.flatnonzero(self.min_eigenvalues < 0):
            projected[t] = nearest_correlation(kernels[t])

        self.projection_distances = np.linalg.norm(projected - kernels, axis=(1, 2))
        values, vectors = np.linalg.eigh(projected[:-1])
        self._step_roots = (
            vectors * np.sqrt(gaps[:, None] * values.clip(min=0))[:, None, :]
        )
        self._sqrt_gaps = np.sqrt(gaps)
        self._cumulative = np.cumsum(gaps[:, None, None] * projected[:-1], axis=0)
        self._years, self._items = np.indices((gaps.size, self.n_items)).reshape(2, -1)

    def _components(
        self,
        rows: tuple[np.ndarray, np.ndarray],
        columns: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        t, j = rows
        u, k = columns
        shared = np.minimum.outer(t, u)
        return self._cumulative[shared, j[:, None], k], self.elapsed[shared]

    def covariance(self, omega: float, psi: float) -> np.ndarray:
        """Return the Year-Major Prior Covariance."""
        cumulative = omega**2 * self._cumulative + psi**2 * self.elapsed[:, None, None]
        time = np.arange(self.elapsed.size)
        blocks = cumulative[np.minimum.outer(time, time)]
        dimension = self.elapsed.size * self.n_items
        return blocks.transpose(0, 2, 1, 3).reshape(dimension, dimension)

    def _draw_centered(
        self,
        rng: np.random.Generator,
        size: int,
        omega: float,
        psi: float,
    ) -> np.ndarray:
        noise = rng.standard_normal((self.elapsed.size, self.n_items, size))
        steps = omega * (self._step_roots @ noise)
        common = rng.standard_normal((self.elapsed.size, 1, size))
        steps += psi * self._sqrt_gaps[:, None, None] * common
        return steps.cumsum(axis=0).reshape(-1, size)


def _covariance_root(covariance: np.ndarray) -> np.ndarray:
    try:
        return cholesky(covariance, lower=True)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(covariance)
        return vectors * np.sqrt(values.clip(min=0))


@dataclass(frozen=True)
class ConditionalScales:
    """Store Year-Major Gaussian Moments Excluding the Fixed Base Year."""

    mean: np.ndarray
    covariance: np.ndarray
    delta_mean: float
    delta_variance: float
    n_items: int

    @cached_property
    def _root(self) -> np.ndarray:
        return _covariance_root(self.covariance)

    def draw(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draw Paths With Shape (Size, Years, Items) Including the Base Year."""
        samples = self.mean + rng.standard_normal((size, self.mean.size)) @ self._root.T
        paths = samples.reshape(size, self.mean.size // self.n_items, self.n_items)
        return np.pad(paths, ((0, 0), (1, 0), (0, 0)))


@dataclass(frozen=True)
class _RestrictedFit:
    factor: np.ndarray
    design: np.ndarray
    residual: np.ndarray
    drift: float
    variance: float


@dataclass(frozen=True)
class HyperparameterPosterior:
    """Store Importance Draws in Log Omega and Log Psi Coordinates."""

    draws: np.ndarray
    weights: np.ndarray

    @property
    def ess(self) -> float:
        return float(1 / (self.weights @ self.weights))

    def summaries(self) -> pl.DataFrame:
        """Summarize the Weighted Posterior on the Original Scales."""
        rows = []
        positive = self.weights > 0
        weights = self.weights[positive]

        for name, logs in zip(("omega", "psi"), self.draws[positive].T, strict=True):
            values = np.exp(logs)
            mean = weights @ values
            sd = np.sqrt(weights @ ((values - mean) ** 2))
            quantiles = np.quantile(
                values, [0.05, 0.5, 0.95], weights=weights, method="inverted_cdf"
            )
            rows.append((name, mean, sd, *quantiles))

        return pl.DataFrame(
            rows, schema=["parameter", "mean", "sd", "p05", "p50", "p95"], orient="row"
        )


@dataclass(frozen=True)
class WalkPosterior:
    """Draw Scale Paths From the Importance-Weighted Gaussian Mixture."""

    model: WalkModel
    hyperparameters: HyperparameterPosterior

    def draw(
        self,
        rng: np.random.Generator,
        size: int,
        *,
        components: int | None = None,
    ) -> np.ndarray:
        """Resample Stratified Components, Defaulting to Four Times the Square Root of Size."""
        if size < 1 or (components is not None and components < 1):
            raise ValueError("Supply Positive Path and Component Counts")

        if components is None:
            components = int(np.ceil(4 * np.sqrt(size)))

        n = min(size, components)
        cumulative = self.hyperparameters.weights.cumsum()
        strata = (np.arange(n) + rng.random(n)) / n
        indices = np.searchsorted(cumulative, strata * cumulative[-1], side="right")
        rng.shuffle(indices)
        batch_sizes = size // n + (np.arange(n) < size % n)
        selected, counts = np.unique(
            np.repeat(indices, batch_sizes), return_counts=True
        )
        paths = np.concatenate(
            [
                self.model._draw_conditional(
                    self.hyperparameters.draws[i], rng, int(count)
                )
                for i, count in zip(selected, counts, strict=True)
            ]
        )
        rng.shuffle(paths)
        return paths


def _hessian(objective: Callable[[np.ndarray], float], mode: np.ndarray) -> np.ndarray:
    step = 1e-3
    directions = step * np.eye(mode.size)
    curvature = np.empty((mode.size, mode.size))

    for i, a in enumerate(directions):
        for j in range(i + 1):
            b = directions[j]
            forward = objective(mode + a + b) - objective(mode + a - b)
            backward = objective(mode - a + b) - objective(mode - a - b)
            curvature[i, j] = curvature[j, i] = (forward - backward) / (4 * step**2)

    return curvature


class WalkModel:
    """Condition the Walk on Arbitrarily Ordered First-Stage Observations."""

    def __init__(
        self,
        prior: WalkPrior,
        observed: np.ndarray,
        year_index: np.ndarray,
        item_index: np.ndarray,
        sampling_covariance: np.ndarray,
    ) -> None:
        """Use Zero-Based Survey and Item Indices, Excluding Survey Index Zero."""
        if not observed.size or np.any(
            (year_index < 1) | (year_index > prior.elapsed.size)
        ):
            raise ValueError("Supply Post-Base Observations With Valid Survey Indices")

        if np.any((item_index < 0) | (item_index >= prior.n_items)):
            raise ValueError("Supply Valid Item Indices")

        self.prior = prior
        self._indices = (year_index - 1, item_index)
        self._base, self._common = prior._components(self._indices, self._indices)
        self._sampling = sampling_covariance
        self._data = np.column_stack((prior.elapsed[year_index - 1], observed))

    def _restricted_fit(self, omega: float, psi: float) -> _RestrictedFit:
        covariance = self._sampling + omega**2 * self._base + psi**2 * self._common
        factor = cholesky(covariance, lower=True, check_finite=False)
        design, response = solve_triangular(factor, self._data, lower=True).T
        variance = 1 / (design @ design)
        drift = variance * (design @ response)
        return _RestrictedFit(
            factor, design, response - drift * design, drift, variance
        )

    @cached_property
    def _contrasts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        # eliminate flat drift by differencing against the last observed year.
        elapsed, response = self._data.T
        pivot = np.argmax(elapsed)
        keep = np.arange(elapsed.size) != pivot
        ratio = elapsed[keep] / elapsed[pivot]

        def contrast(matrix: np.ndarray) -> np.ndarray:
            return matrix[keep] - ratio[:, None] * matrix[pivot]

        base = contrast(contrast(self._base).T)
        sampling = contrast(contrast(self._sampling).T)
        # diagonalize sampling and item dispersion once. common shocks have year rank.
        total = base + sampling
        values, vectors = eigh(base, total)
        gaps = np.diff(self.prior.elapsed, prepend=0)
        active = self._indices[0][:, None] >= np.arange(gaps.size)
        shocks = vectors.T @ contrast(active * np.sqrt(gaps))
        data = vectors.T @ (response[keep] - ratio * response[pivot])
        constant = (
            2 * np.log(cholesky(total).diagonal()).sum()
            + keep.sum() * np.log(2 * np.pi)
        ) / 2
        return values.clip(0, 1), shocks, data, constant + np.log(elapsed[pivot])

    def log_likelihood(self, theta: np.ndarray) -> float:
        """Integrate the Common Drift Against Unit Flat Density."""
        values, shocks, data, constant = self._contrasts
        log_omega, log_psi = theta
        diagonal = 1 - values + np.exp(2 * log_omega) * values
        scaled = shocks * np.exp(log_psi) / np.sqrt(diagonal[:, None])
        response = data / np.sqrt(diagonal)
        factor = cholesky(np.eye(shocks.shape[1]) + scaled.T @ scaled, lower=True)
        effects = cho_solve((factor, True), scaled.T @ response)
        residual = response - scaled @ effects
        quadratic = residual @ residual + effects @ effects
        return float(
            -constant
            - np.log(factor.diagonal()).sum()
            - (np.log(diagonal).sum() + quadratic) / 2
        )

    def log_posterior(self, theta: np.ndarray) -> float:
        """Evaluate the Marginal Density in Log Omega and Log Psi Coordinates."""
        return self.log_likelihood(theta) + float(np.sum(theta))

    def posterior(self, rng: np.random.Generator, size: int = 1024) -> WalkPosterior:
        """Importance-Correct a Student Proposal Based on the Modal Curvature."""
        elapsed, observed = self._data.T

        if observed.size <= 3:
            raise ValueError(
                "Need Four Scale Observations for a Proper Dispersion Posterior"
            )

        residual = observed - elapsed * ((elapsed @ observed) / (elapsed @ elapsed))
        scale = np.sqrt(np.mean((residual**2 + self._sampling.diagonal()) / elapsed))

        def objective(point: np.ndarray) -> float:
            return -self.log_posterior(point)

        start = np.full(2, np.log(max(scale, np.finfo(float).eps)))
        result = minimize(
            objective,
            start,
            method="Nelder-Mead",
            options={
                "initial_simplex": np.vstack([start, start + 0.5 * np.eye(start.size)])
            },
        )

        if not result.success:
            raise RuntimeError(result.message)

        covariance = np.linalg.inv(_hessian(objective, result.x))
        proposal = multivariate_t(loc=result.x, shape=covariance, df=7)
        draws = np.atleast_2d(proposal.rvs(size=size, random_state=rng))
        log_weights = np.array(
            [self.log_posterior(draw) for draw in draws]
        ) - proposal.logpdf(draws)
        weights = np.exp(log_weights - logsumexp(log_weights))
        return WalkPosterior(self, HyperparameterPosterior(draws, weights))

    @cached_property
    def _sampling_root(self) -> np.ndarray:
        return _covariance_root(self._sampling)

    @cached_property
    def _cross_components(self) -> tuple[np.ndarray, np.ndarray]:
        grid = (self.prior._years, self.prior._items)
        return self.prior._components(self._indices, grid)

    def _cross_covariance(self, omega: float, psi: float) -> np.ndarray:
        base, common = self._cross_components
        return omega**2 * base + psi**2 * common

    def _draw_conditional(
        self,
        theta: np.ndarray,
        rng: np.random.Generator,
        size: int,
    ) -> np.ndarray:
        omega, psi = np.exp(theta)
        fit = self._restricted_fit(omega, psi)
        drift = rng.normal(fit.drift, np.sqrt(fit.variance), size)
        paths = self.prior._draw_centered(rng, size, omega, psi)
        paths += self.prior.elapsed[self.prior._years, None] * drift
        year, item = self._indices
        simulated = paths[year * self.prior.n_items + item]
        simulated += self._sampling_root @ rng.standard_normal(simulated.shape)
        # correct each joint draw by its observed prediction error at fixed drift.
        correction = cho_solve((fit.factor, True), self._data[:, 1, None] - simulated)
        paths += self._cross_covariance(omega, psi).T @ correction
        shaped = paths.T.reshape(size, -1, self.prior.n_items)
        return np.pad(shaped, ((0, 0), (1, 0), (0, 0)))

    def conditional(self, theta: np.ndarray) -> ConditionalScales:
        """Condition All Scales on Theta and Integrate Common Drift Uncertainty."""
        omega, psi = np.exp(theta)
        fit = self._restricted_fit(omega, psi)
        prior = self.prior
        cross = solve_triangular(
            fit.factor, self._cross_covariance(omega, psi), lower=True
        )
        elapsed = prior.elapsed[prior._years]
        mean = elapsed * fit.drift + fit.residual @ cross
        remaining_drift = elapsed - fit.design @ cross
        covariance = prior.covariance(omega, psi) - cross.T @ cross
        covariance += fit.variance * np.outer(remaining_drift, remaining_drift)
        return ConditionalScales(
            mean, covariance, fit.drift, fit.variance, prior.n_items
        )

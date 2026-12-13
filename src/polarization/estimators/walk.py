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


class WalkPrior:
    """Accumulate Gap-Weighted Kernels in Survey Order."""

    def __init__(self, years: np.ndarray, correlations: np.ndarray) -> None:
        gaps = np.diff(years)

        if np.any(gaps <= 0):
            raise ValueError("Supply Survey Years in Strictly Increasing Order")

        self.elapsed = np.asarray(years[1:] - years[0], dtype=float)
        self.n_items = correlations.shape[1]
        kernels = np.square(correlations[:-1], dtype=float)
        values, vectors = np.linalg.eigh(kernels)
        self.min_eigenvalues = values[:, 0].copy()
        for t in np.flatnonzero(self.min_eigenvalues < 0):
            kernels[t] = (vectors[t] * values[t].clip(min=0)) @ vectors[t].T

        self._cumulative = np.cumsum(gaps[:, None, None] * kernels, axis=0)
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

    def covariance(self, eta: float) -> np.ndarray:
        """Return the Year-Major Prior Covariance per Unit Omega Squared."""
        cumulative = self._cumulative + eta * self.elapsed[:, None, None]
        time = np.arange(self.elapsed.size)
        blocks = cumulative[np.minimum.outer(time, time)]
        dimension = self.elapsed.size * self.n_items
        return blocks.transpose(0, 2, 1, 3).reshape(dimension, dimension)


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
        values, vectors = np.linalg.eigh(self.covariance)
        return vectors * np.sqrt(values.clip(min=0))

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
    """Store Importance Draws in Log Omega and Log Eta Coordinates."""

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

        for name, logs in zip(("omega", "eta"), self.draws[positive].T, strict=True):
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
        self, rng: np.random.Generator, size: int, *, components: int = 32
    ) -> np.ndarray:
        """Share Each Conditional Factorization Across a Batch of Paths."""
        weights = self.hyperparameters.weights
        n = min(components, size)
        indices = rng.choice(len(weights), size=n, p=weights)
        batch_sizes = size // n + (np.arange(n) < size % n)
        selected, counts = np.unique(
            np.repeat(indices, batch_sizes), return_counts=True
        )
        paths = np.concatenate(
            [
                self.model.conditional(self.hyperparameters.draws[i]).draw(
                    rng, int(count)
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

    def _restricted_fit(self, omega_squared: float, eta: float) -> _RestrictedFit:
        covariance = self._sampling + omega_squared * (self._base + eta * self._common)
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
        log_omega, log_eta = theta
        diagonal = 1 - values + np.exp(2 * log_omega) * values
        scaled = shocks * np.exp(log_omega + log_eta / 2) / np.sqrt(diagonal[:, None])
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
        """Evaluate the Marginal Density in Log Omega and Log Eta Coordinates."""
        log_omega, log_eta = theta
        log_prior = 2 * log_omega + log_eta - np.exp(log_eta / 2)
        return self.log_likelihood(theta) + log_prior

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

        start = np.array([np.log(max(scale, np.finfo(float).eps)), 0.0])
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

    def conditional(self, theta: np.ndarray) -> ConditionalScales:
        """Condition All Scales on Theta and Integrate Common Drift Uncertainty."""
        omega_squared, eta = np.exp(theta * [2, 1])
        fit = self._restricted_fit(omega_squared, eta)
        prior = self.prior
        grid = (prior._years, prior._items)
        base, common = prior._components(self._indices, grid)
        cross = solve_triangular(
            fit.factor, omega_squared * (base + eta * common), lower=True
        )
        elapsed = prior.elapsed[prior._years]
        mean = elapsed * fit.drift + fit.residual @ cross
        remaining_drift = elapsed - fit.design @ cross
        covariance = omega_squared * prior.covariance(eta) - cross.T @ cross
        covariance += fit.variance * np.outer(remaining_drift, remaining_drift)
        return ConditionalScales(
            mean, covariance, fit.drift, fit.variance, prior.n_items
        )

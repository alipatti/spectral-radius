from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.linalg import cho_solve, cholesky, eigh, solve_triangular
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import multivariate_t


class WalkPrior:
    """Accumulate Gap-Weighted Kernels in Survey Order."""

    def __init__(self, years: np.ndarray, kernels: np.ndarray) -> None:
        gaps = np.diff(years)

        self.elapsed = np.asarray(years[1:] - years[0], dtype=float)
        self.n_items = kernels.shape[1]
        values, vectors = np.linalg.eigh(kernels)
        self._step_roots = (
            vectors * np.sqrt(gaps[:, None] * values.clip(min=0))[:, None, :]
        )
        self._sqrt_gaps = np.sqrt(gaps)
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
class _RestrictedFit:
    factor: np.ndarray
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


@dataclass(frozen=True)
class WalkPosterior:
    """Draw Scale Paths From the Importance-Weighted Gaussian Mixture."""

    model: WalkModel
    hyperparameters: HyperparameterPosterior

    def draw(
        self,
        rng: np.random.Generator,
        size: int,
    ) -> np.ndarray:
        """Draw Paths From Stratified Posterior Components."""
        if size < 1:
            raise ValueError("Supply a Positive Path Count")

        n = min(size, int(np.ceil(4 * np.sqrt(size))))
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


@dataclass(frozen=True)
class ScaleObservations:
    """Align Post-Base Scale Estimates With Both Sampling Covariance Axes."""

    values: np.ndarray
    year_index: np.ndarray
    item_index: np.ndarray
    covariance: np.ndarray
    common_items: bool = True

    @property
    def sufficient(self) -> bool:
        """Require Common Item Coordinates and Enough Post-Base Observations."""
        return (
            self.common_items
            and self.values.size >= 4
            and np.unique(self.year_index).size >= 3
        )


class WalkModel:
    """Condition the Walk on Arbitrarily Ordered First-Stage Observations."""

    def __init__(
        self,
        prior: WalkPrior,
        scales: ScaleObservations,
    ) -> None:
        """Use Zero-Based Survey and Item Indices, Excluding Survey Index Zero."""
        observed, year_index, item_index = (
            scales.values,
            scales.year_index,
            scales.item_index,
        )

        self.prior = prior
        self._sufficient = scales.sufficient
        self._indices = (year_index - 1, item_index)
        self._base, self._common = prior._components(self._indices, self._indices)
        self._sampling = scales.covariance
        self._data = np.column_stack((prior.elapsed[year_index - 1], observed))

    def _restricted_fit(self, omega: float, psi: float) -> _RestrictedFit:
        covariance = self._sampling + omega**2 * self._base + psi**2 * self._common
        factor = cholesky(covariance, lower=True, check_finite=False)
        design, response = solve_triangular(factor, self._data, lower=True).T
        variance = 1 / (design @ design)
        drift = variance * (design @ response)
        return _RestrictedFit(factor, drift, variance)

    @cached_property
    def _contrasts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        return values.clip(0, 1), shocks, data

    def log_likelihood(self, theta: np.ndarray) -> float:
        """Return the Drift-Integrated Log Likelihood up to a Constant."""
        values, shocks, data = self._contrasts
        log_omega, log_psi = theta
        diagonal = 1 - values + np.exp(2 * log_omega) * values
        scaled = shocks * np.exp(log_psi) / np.sqrt(diagonal[:, None])
        response = data / np.sqrt(diagonal)
        factor = cholesky(np.eye(shocks.shape[1]) + scaled.T @ scaled, lower=True)
        effects = cho_solve((factor, True), scaled.T @ response)
        residual = response - scaled @ effects
        quadratic = residual @ residual + effects @ effects
        return float(
            -np.log(factor.diagonal()).sum() - (np.log(diagonal).sum() + quadratic) / 2
        )

    def log_posterior(self, theta: np.ndarray) -> float:
        """Evaluate the Marginal Density in Log Omega and Log Psi Coordinates."""
        return self.log_likelihood(theta) + float(np.sum(theta))

    @cached_property
    def identified(self) -> bool:
        """Check Whether the Dispersion Posterior Is Proper."""
        if not self._sufficient:
            return False

        values, shocks, _ = self._contrasts
        # flat scale priors need two contrasts per dispersion and three jointly.
        positive = values > len(values) * np.finfo(float).eps
        rank = positive.sum()

        return bool(
            rank > 2
            or (
                rank == 2
                and np.linalg.norm(shocks[~positive])
                > np.linalg.norm(shocks) * len(values) * np.finfo(float).eps
            )
        )

    def posterior(self, rng: np.random.Generator, size: int = 1024) -> WalkPosterior:
        """Importance-Correct a Student Proposal Based on the Modal Curvature."""
        if not self.identified:
            raise ValueError("Unidentified Dispersion Posterior")

        elapsed, observed = self._data.T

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

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from polarization.estimators.first_stage import FirstStage
from polarization.estimators.two_stage import project_kernels
from polarization.estimators.walk import (
    HyperparameterPosterior,
    ScaleObservations,
    WalkModel,
    WalkPosterior,
    WalkPrior,
)


@pytest.fixture
def surveys() -> tuple[np.ndarray, np.ndarray]:
    years = np.array([1990, 1991, 1995, 1997])
    correlations = np.array([np.eye(3) * (1 - r) + r for r in (0.1, -0.4, 0.8, 0.6)])
    return years, correlations


def _paths(
    rng: np.random.Generator,
    years: np.ndarray,
    correlations: np.ndarray,
    omega: float,
    psi: float,
    size: int,
) -> np.ndarray:
    q = correlations.shape[-1]
    steps = []
    for gap, matrix in zip(np.diff(years), correlations[:-1], strict=True):
        drift = rng.normal(0.07, psi / np.sqrt(gap), (size, 1))
        growth = rng.multivariate_normal(
            np.zeros(q), matrix**2 * omega**2 / gap, size=size
        )
        steps.append(gap * (growth + drift))

    return np.cumsum(steps, axis=0).transpose(1, 0, 2)


def test_project_walk_kernel() -> None:
    """Find the Nearest Feasible Correlation Kernel."""
    matrix = np.array([[1, 0.95, 0.95], [0.95, 1, 0], [0.95, 0, 1]])
    (projected, _), minimum, distances = project_kernels(np.stack([matrix, np.eye(3)]))
    assert np.allclose(projected.diagonal(), 1)
    assert np.linalg.eigvalsh(projected)[0] >= -1e-12
    assert np.allclose(minimum, [np.linalg.eigvalsh(matrix)[0], 1])
    assert np.linalg.norm(projected - matrix) == pytest.approx(0.437197, abs=1e-6)
    assert distances == pytest.approx([np.linalg.norm(projected - matrix), 0])


def _dense_covariance(
    years: np.ndarray, kernels: np.ndarray, omega: float, psi: float
) -> np.ndarray:
    time = np.arange(len(kernels))
    shared = np.minimum.outer(time, time)
    steps = np.diff(years)[:, None, None] * (omega**2 * kernels + psi**2)
    n = len(time) * kernels.shape[1]
    return steps.cumsum(axis=0)[shared].transpose(0, 2, 1, 3).reshape(n, n)


def test_restricted_likelihood_matches_wide_prior(
    surveys: tuple[np.ndarray, np.ndarray],
) -> None:
    """Remove the Wide Drift Prior Density From the Dense Gaussian Likelihood."""
    years, correlations = surveys
    t = np.array([3, 1, 2, 3])
    j = np.array([2, 1, 0, 0])
    observed = np.array([-0.2, 0.1, 0.4, 0.3])
    sampling = 0.06 * np.eye(4) + 0.02
    model = WalkModel(
        WalkPrior(years, correlations[:-1] ** 2),
        ScaleObservations(observed, t, j, sampling),
    )
    elapsed = years[t] - years[0]
    index = 3 * (t - 1) + j
    differences = []
    for omega, psi in [(0.37, 0.4), (0.11, 0.21)]:
        full = _dense_covariance(years, correlations[:-1] ** 2, omega, psi)
        covariance = (
            full[np.ix_(index, index)] + sampling + 1e6 * np.outer(elapsed, elapsed)
        )
        theta = np.log([omega, psi])
        differences.append(
            model.log_posterior(theta)
            - theta.sum()
            - multivariate_normal.logpdf(observed, cov=covariance)
        )
    assert differences[0] == pytest.approx(differences[1], abs=2e-6)


def test_binary_scale_interval_coverage(surveys: tuple[np.ndarray, np.ndarray]) -> None:
    """Cover an Unobserved Item Across Independent Surveys at Known Hyperparameters."""
    years, correlations = surveys
    rng = np.random.default_rng(213)
    omega, psi = 0.24, 0.24 * np.sqrt(0.65)
    paths = _paths(rng, years, correlations, omega, psi, 3000)
    t = np.array([3, 1, 2, 1])
    j = np.array([0, 1, 0, 0])
    sampling = 0.01 * np.eye(4) + 0.003
    errors = rng.multivariate_normal(np.zeros(4), sampling, size=len(paths))
    prior = WalkPrior(years, correlations[:-1] ** 2)
    theta = np.log([omega, psi])
    covered = []
    for path, error in zip(paths, errors, strict=True):
        observed = ScaleObservations(path[t - 1, j] + error, t, j, sampling)
        draws = WalkModel(prior, observed)._draw_conditional(theta, rng, 512)
        lower, upper = np.quantile(draws[:, 1:, 2], [0.05, 0.95], axis=0)
        covered.append((lower <= path[:, 2]) & (path[:, 2] <= upper))

    assert np.all(np.abs(np.mean(covered, axis=0) - 0.90) < 0.025)


def test_draws_include_fixed_base_and_posterior_covariance(
    surveys: tuple[np.ndarray, np.ndarray],
) -> None:
    """Sample the Joint Scale Posterior With an Exactly Fixed Base Year."""
    years, correlations = surveys
    model = WalkModel(
        WalkPrior(years, correlations[:-1] ** 2),
        ScaleObservations(
            np.array([1.0]), np.array([2]), np.array([1]), np.array([[0.1]])
        ),
    )
    theta = np.log([0.3, 0.7])
    prior = _dense_covariance(years, correlations[:-1] ** 2, *np.exp(theta))
    elapsed = np.repeat(years[1:] - years[0], 3)
    total = prior[4, 4] + 0.1
    gain = prior[:, 4] / total
    mean = elapsed / elapsed[4]
    remaining = elapsed - gain * elapsed[4]
    covariance = (
        prior
        - np.outer(gain, prior[4])
        + np.outer(remaining, remaining) * total / elapsed[4] ** 2
    )
    sampler = WalkPosterior(model, HyperparameterPosterior(theta[None], np.ones(1)))
    draws = sampler.draw(np.random.default_rng(721), 40000)
    stacked = draws[:, 1:].reshape(len(draws), -1)
    assert np.all(draws[:, 0] == 0)
    variances = covariance.diagonal()
    mean_se = np.sqrt(variances / len(draws))
    covariance_se = np.sqrt(
        (np.outer(variances, variances) + covariance**2) / (len(draws) - 1)
    )
    assert np.all(np.abs(stacked.mean(axis=0) - mean) < 4.5 * mean_se)
    assert np.all(np.abs(np.cov(stacked.T) - covariance) < 4.5 * covariance_se)


def test_improper_dispersion_posterior(
    surveys: tuple[np.ndarray, np.ndarray],
) -> None:
    """Reject Three Observations Under the Improper Scale Prior."""
    years, correlations = surveys
    t = np.arange(1, len(years))
    model = WalkModel(
        WalkPrior(years, correlations[:-1] ** 2),
        ScaleObservations(
            (years[t] - years[0]) * 0.15, t, np.zeros(t.size, dtype=int), np.eye(t.size)
        ),
    )
    with pytest.raises(ValueError, match="Unidentified Dispersion Posterior"):
        model.posterior(np.random.default_rng(0))


def test_importance_posterior_matches_grid() -> None:
    """Recover Grid Moments of Both Log Parameters and an Unobserved Scale."""
    years = np.array([0, 1, 3, 5, 8])
    q = 4
    kernels = np.broadcast_to(0.5 + 0.5 * np.eye(q), (len(years) - 1, q, q))
    prior = WalkPrior(years, kernels)
    t, j = np.indices((4, 3)).reshape(2, -1)
    indices = q * t + j
    elapsed = years[t + 1]
    observed = np.array(
        [0.1, -0.1, 0.3, 0.3, 0.0, -0.2, 0.6, -0.3, 0.1, 0.5, 0.0, -0.4]
    )
    sampling = 0.006 * np.eye(t.size) + 0.002
    model = WalkModel(prior, ScaleObservations(observed, t + 1, j, sampling))

    # integrate a dense gaussian directly on a uniform log-coordinate grid.
    log_omegas = np.linspace(-10, 2, 151)
    log_psis = np.linspace(-16, 6, 166)
    omega2 = np.exp(2 * log_omegas)
    log_masses, moments = [], []

    base = _dense_covariance(years, kernels, 1, 0)
    common = _dense_covariance(years, kernels, 0, 1)

    for log_psi in log_psis:
        covariance = omega2[:, None, None] * base + np.exp(2 * log_psi) * common
        total = covariance[:, indices[:, None], indices] + sampling
        data = np.broadcast_to(
            np.column_stack([elapsed, observed]).astype(float), (len(total), len(t), 2)
        )
        precision_design, precision_y = np.linalg.solve(total, data).transpose(2, 0, 1)
        drift_variance = 1 / (precision_design @ elapsed)
        drift = drift_variance * (precision_y @ elapsed)
        log_like = (
            np.log(drift_variance)
            - 2
            * np.log(np.linalg.cholesky(total).diagonal(axis1=1, axis2=2)).sum(axis=1)
            - precision_y @ observed
            + drift**2 / drift_variance
        ) / 2
        log_masses.extend(log_like + log_omegas + log_psi)

        cross = covariance[:, -1, indices]
        remaining = years[-1] - (cross * precision_design).sum(axis=1)
        mean = (cross * precision_y).sum(axis=1) + remaining * drift
        variance = (
            covariance[:, -1, -1]
            - (cross * np.linalg.solve(total, cross[..., None])[..., 0]).sum(axis=1)
            + remaining**2 * drift_variance
        )
        moments.extend(
            np.column_stack(
                [log_omegas, np.full(len(total), log_psi), mean, mean**2 + variance]
            )
        )

    mass = np.exp(log_masses - np.max(log_masses))
    grid = np.array(moments)
    expected = np.average(grid[:, :3], axis=0, weights=mass)
    second = np.column_stack([grid[:, :2] ** 2, grid[:, 3]])
    expected_sd = np.sqrt(np.average(second, axis=0, weights=mass) - expected**2)

    rng = np.random.default_rng(329)
    posterior = model.posterior(rng, 16000)
    hyper = posterior.hyperparameters
    mean_theta = hyper.weights @ hyper.draws
    sd_theta = np.sqrt(hyper.weights @ (hyper.draws - mean_theta) ** 2)
    s = posterior.draw(rng, 32000)[:, -1, -1]
    assert np.all(np.abs(np.r_[mean_theta, s.mean()] - expected) < 0.04 * expected_sd)
    assert np.allclose(np.r_[sd_theta, s.std()], expected_sd, rtol=0.04)


@pytest.mark.parametrize("n_years", [1, 2])
def test_common_dispersion_requires_year_contrasts(n_years: int) -> None:
    years = np.arange(n_years + 1)
    prior = WalkPrior(years, np.tile(np.eye(4), (n_years, 1, 1)))
    t, j = np.indices((n_years, 4)).reshape(2, -1)
    model = WalkModel(
        prior, ScaleObservations(np.zeros(len(t)), t + 1, j, np.eye(len(t)))
    )

    with pytest.raises(ValueError, match="Unidentified Dispersion Posterior"):
        model.posterior(np.random.default_rng(0))


def test_shared_rank_two_dispersion_tail() -> None:
    """Reject Two Dispersions Supported on the Same Two Drift Contrasts."""
    prior = WalkPrior(np.arange(4), np.ones((3, 2, 2)))
    t, j = np.indices((3, 2)).reshape(2, -1)
    observed = ScaleObservations(np.zeros(len(t)), t + 1, j, np.eye(len(t)))
    with pytest.raises(ValueError, match="Unidentified Dispersion Posterior"):
        WalkModel(prior, observed).posterior(np.random.default_rng(0))


def test_walk_uses_labeled_scale_observations(first_stage: FirstStage) -> None:
    """Preserve Conditioning When Observations and Covariance Axes Move Together."""
    observations = first_stage.scales
    covariance = observations.covariance
    assert np.any(np.triu(covariance, 1) != 0)
    order = np.random.default_rng(41).permutation(len(covariance))
    permuted = replace(
        observations,
        values=observations.values[order],
        year_index=observations.year_index[order],
        item_index=observations.item_index[order],
        covariance=covariance[np.ix_(order, order)],
    )

    kernels, _, _ = project_kernels(
        np.stack(
            [k.corrected(first_stage.correction) for k in first_stage.kernels[:-1]]
        )
    )
    prior = WalkPrior(first_stage.years, kernels)
    theta = np.log([0.1, 0.2])
    original = WalkModel(prior, observations)
    shuffled = WalkModel(prior, permuted)
    assert np.isclose(original.log_posterior(theta), shuffled.log_posterior(theta))
    paths = [
        model._draw_conditional(theta, np.random.default_rng(41), 20000)[:, 1:].reshape(
            20000, -1
        )
        for model in (original, shuffled)
    ]
    assert np.allclose(paths[0].mean(axis=0), paths[1].mean(axis=0), atol=0.01)
    assert np.allclose(np.cov(paths[0].T), np.cov(paths[1].T), atol=0.004)

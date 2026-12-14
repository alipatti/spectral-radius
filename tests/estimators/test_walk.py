import numpy as np
import pytest
from loguru import logger
from scipy.stats import multivariate_normal, norm

from polarization.estimators.two_stage import nearest_correlation, project_kernels
from polarization.estimators.walk import (
    HyperparameterPosterior,
    ScaleObservations,
    WalkModel,
    WalkPosterior,
    WalkPrior,
)
from polarization.reporting import hyperparameter_summary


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


def test_walk_covariance_accumulates_shared_steps(
    surveys: tuple[np.ndarray, np.ndarray],
) -> None:
    """Accumulate Independent Annualized Growth Across Unequal Gaps."""
    years, correlations = surveys
    omega, psi = 0.31, 0.19
    expected = np.zeros((9, 9))

    for t, gap in enumerate(np.diff(years)):
        expected[3 * t :, 3 * t :] += np.tile(
            gap * (omega**2 * correlations[t] ** 2 + psi**2), (3 - t, 3 - t)
        )

    assert np.allclose(
        WalkPrior(years, correlations[:-1] ** 2).covariance(omega, psi), expected
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_project_walk_kernel(dtype: type) -> None:
    """Find a Feasible Kernel Closer Than Clipping and Rescaling."""
    matrix = np.array([[1, 0.95, 0.95], [0.95, 1, 0], [0.95, 0, 1]], dtype=dtype)
    kernels = np.stack([matrix, np.eye(3, dtype=dtype)])
    repaired, minimum, distances = project_kernels(kernels)
    prior = WalkPrior(np.array([0, 2]), repaired[:-1])
    projected = prior.covariance(1, 0) / 2
    np.testing.assert_allclose(projected, nearest_correlation(matrix))
    values, vectors = np.linalg.eigh(matrix)
    clipped = (vectors * values.clip(min=0)) @ vectors.T
    sd = np.sqrt(clipped.diagonal())
    rescaled = clipped / np.outer(sd, sd)
    assert np.allclose(projected.diagonal(), 1)
    assert np.linalg.eigvalsh(projected)[0] >= -1e-12
    assert np.linalg.norm(projected - matrix) <= np.linalg.norm(rescaled - matrix)
    assert np.linalg.norm(projected - matrix) == pytest.approx(0.437197, abs=1e-6)
    assert np.allclose(minimum, [values[0], 1])
    assert np.allclose(distances, [np.linalg.norm(projected - matrix), 0])


def test_restricted_likelihood_matches_wide_prior(
    surveys: tuple[np.ndarray, np.ndarray],
) -> None:
    """Remove the Wide Drift Prior Density From the Dense Gaussian Likelihood."""
    years, correlations = surveys
    t = np.array([3, 1, 2, 3])
    j = np.array([2, 1, 0, 0])
    observed = np.array([-0.2, 0.1, 0.4, 0.3])
    sampling = 0.06 * np.eye(4) + 0.02
    omega, psi = 0.37, 0.4
    covariance = sampling.copy()
    for step, gap in enumerate(np.diff(years)):
        active = t > step
        covariance += (
            gap
            * np.outer(active, active)
            * (omega**2 * correlations[step][np.ix_(j, j)] ** 2 + psi**2)
        )

    drift_sd = 1000
    elapsed = years[t] - years[0]
    covariance += drift_sd**2 * np.outer(elapsed, elapsed)
    expected = multivariate_normal.logpdf(observed, cov=covariance) - norm.logpdf(
        0, scale=drift_sd
    )
    model = WalkModel(
        WalkPrior(years, correlations[:-1] ** 2),
        ScaleObservations(observed, t, j, sampling),
    )
    assert model.log_likelihood(np.log([omega, psi])) == pytest.approx(
        expected, abs=2e-6
    )
    assert model.log_posterior(np.log([omega, psi])) == pytest.approx(
        expected + np.log(omega) + np.log(psi), abs=2e-6
    )


@pytest.mark.slow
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
    covered = []
    for path, error in zip(paths, errors, strict=True):
        observed = path[t - 1, j] + error
        model = WalkModel(prior, ScaleObservations(observed, t, j, sampling))
        posterior = model.conditional(np.log([omega, psi]))
        difference = path[:, 2] - posterior.mean[2::3]
        covered.append(
            np.abs(difference)
            <= norm.ppf(0.95) * np.sqrt(posterior.covariance.diagonal()[2::3])
        )

    logger.info("Binary coverage counts: {} of {}", np.sum(covered, axis=0), len(paths))
    assert np.all(np.abs(np.mean(covered, axis=0) - 0.90) < 0.025)


@pytest.mark.slow
@pytest.mark.parametrize("mixture", [False, True])
def test_draws_include_fixed_base_and_posterior_covariance(
    mixture: bool,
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
    posterior = model.conditional(theta)
    sampler = (
        WalkPosterior(model, HyperparameterPosterior(theta[None], np.ones(1)))
        if mixture
        else posterior
    )
    draws = sampler.draw(np.random.default_rng(721), 40000)
    stacked = draws[:, 1:].reshape(len(draws), -1)
    assert np.all(draws[:, 0] == 0)
    variances = posterior.covariance.diagonal()
    mean_se = np.sqrt(variances / len(draws))
    covariance_se = np.sqrt(
        (np.outer(variances, variances) + posterior.covariance**2) / (len(draws) - 1)
    )
    assert np.all(np.abs(stacked.mean(axis=0) - posterior.mean) < 4.5 * mean_se)
    assert np.all(
        np.abs(np.cov(stacked.T) - posterior.covariance) < 4.5 * covariance_se
    )
    assert posterior.delta_mean == pytest.approx(1 / 5)
    assert posterior.delta_variance == pytest.approx((0.1 + 5 * (0.3**2 + 0.7**2)) / 25)


@pytest.mark.slow
def test_posterior_means_recover_walk_parameters() -> None:
    """Recover Both Hyperparameters Across Replicated Noisy Surveys."""
    rng = np.random.default_rng(214)
    years = np.cumsum(rng.integers(1, 4, size=36))
    q = 7
    correlations = np.broadcast_to(0.8 * np.eye(q) + 0.2, (len(years), q, q))
    prior = WalkPrior(years, correlations[:-1] ** 2)
    t, j = np.indices((len(years) - 1, q - 1)).reshape(2, -1)
    sampling = 0.008 * np.eye(t.size) + 0.001
    omega, psi = 0.3, 0.3 * np.sqrt(0.8)
    paths = _paths(rng, years, correlations, omega, psi, 24)
    errors = rng.normal(scale=np.sqrt(0.008), size=(len(paths), t.size))
    errors += rng.normal(scale=np.sqrt(0.001), size=(len(paths), 1))
    means = []
    for path, error in zip(paths, errors, strict=True):
        model = WalkModel(
            prior, ScaleObservations(path[t, j] + error, t + 1, j, sampling)
        )
        means.append(
            hyperparameter_summary(model.posterior(rng).hyperparameters)[
                "mean"
            ].to_numpy()
        )

    logger.info(
        "Recovery over {} replications: bias {}, SD {}",
        len(means),
        np.mean(means, axis=0) - [omega, psi],
        np.std(means, axis=0, ddof=1),
    )
    assert np.allclose(np.mean(means, axis=0), [omega, psi], rtol=0.15)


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
    with pytest.raises(ValueError, match="Proper Dispersion Posterior"):
        model.posterior(np.random.default_rng(0))


@pytest.mark.slow
def test_importance_posterior_matches_grid() -> None:
    """Recover Grid Moments of Both Log Parameters and an Unobserved Scale."""
    years = np.array([0, 1, 3, 5, 8])
    q = 4
    prior = WalkPrior(
        years, np.broadcast_to(0.5 + 0.5 * np.eye(q), (len(years) - 1, q, q))
    )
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

    base = prior.covariance(1, 0)
    common = prior.covariance(0, 1)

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


def test_weighted_hyperparameter_summaries() -> None:
    """Report Means, Spreads, and Quantiles on the Natural Scale."""
    values = np.array([[2, 9], [6, 3], [10, 15]])
    posterior = HyperparameterPosterior(np.log(values), np.array([0.25, 0.75, 0.0]))
    result = hyperparameter_summary(posterior)
    assert result["parameter"].to_list() == ["omega", "psi"]
    np.testing.assert_allclose(
        result.drop("parameter", "ess"),
        [[5, np.sqrt(3), 2, 6, 6], [4.5, np.sqrt(6.75), 3, 3, 9]],
    )
    assert posterior.ess == pytest.approx(1.6)


@pytest.mark.parametrize("n_years", [1, 2])
def test_common_dispersion_requires_year_contrasts(n_years: int) -> None:
    years = np.arange(n_years + 1)
    prior = WalkPrior(years, np.tile(np.eye(4), (n_years, 1, 1)))
    t, j = np.indices((n_years, 4)).reshape(2, -1)
    model = WalkModel(
        prior, ScaleObservations(np.zeros(len(t)), t + 1, j, np.eye(len(t)))
    )

    with pytest.raises(ValueError, match="Three Post-Base Years"):
        model.posterior(np.random.default_rng(0))


def test_shared_rank_two_dispersion_tail() -> None:
    """Reject Two Dispersions Supported on the Same Two Drift Contrasts."""
    prior = WalkPrior(np.arange(4), np.ones((3, 2, 2)))
    t, j = np.indices((3, 2)).reshape(2, -1)
    observed = ScaleObservations(np.zeros(len(t)), t + 1, j, np.eye(len(t)))
    with pytest.raises(ValueError, match="Insufficient Dispersion Rank"):
        WalkModel(prior, observed).posterior(np.random.default_rng(0))

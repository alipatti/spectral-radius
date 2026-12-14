from collections.abc import Callable

import numpy as np
import polars as pl
import pytest
from scipy.special import ndtr, ndtri

from polarization.data.margins import pairwise_margins
from polarization.data.simulated import (
    SimulationConfig,
    draw_parameters,
    simulate_responses,
)
from polarization.data.survey import Survey
from polarization.estimators.correlations import fit_correlations
from polarization.estimators.first_stage import FirstStage, fit_first_stage
from polarization.estimators.sampling import (
    _cell_derivatives,
    cluster_membership,
    correlation_influences,
    stratified_totals,
)


@pytest.mark.slow
def test_sampling_covariance(monte_carlo: tuple[np.ndarray, np.ndarray]) -> None:
    """Recover the Joint Monte Carlo Covariance Including Shared Base-Year Noise."""
    errors, variances = monte_carlo
    empirical = np.cov(errors.T)
    expected = variances.mean(axis=0)
    # empirical standard error of each covariance entry, robust to heavy tails
    centered = errors - errors.mean(axis=0)
    products = centered[:, :, None] * centered[:, None, :]
    mc_se = products.std(axis=0, ddof=1) / np.sqrt(len(errors))
    assert np.all(abs(empirical - expected) < 3.5 * mc_se)


@pytest.mark.slow
def test_sampling_coverage(monte_carlo: tuple[np.ndarray, np.ndarray]) -> None:
    """Cover True Log Scales at the Nominal Gaussian Rate."""
    errors, variances = monte_carlo
    z = errors / np.sqrt(variances.diagonal(axis1=1, axis2=2))
    assert np.all(abs((abs(z) < 1.96).mean(axis=0) - 0.95) < 0.045)


def test_stratum_shift() -> None:
    """Remove Stratum Shifts and Apply the Finite-Sample Factor."""
    totals = np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 1.0]])
    strata = np.array([None, None, "singleton"])
    expected = np.vstack(
        ((totals[:2] - totals[:2].mean(axis=0)) * np.sqrt(2), totals[2])
    )
    totals[:2] += [4, 9]
    order = [1, 2, 0]
    assert np.allclose(stratified_totals(totals[order], strata[order]), expected[order])


@pytest.mark.slow
def test_correlation_variance_calibration(
    duplicate_within_psu: Callable[[Survey], Survey],
) -> None:
    """Recover Pair Sampling Variance and Reduce Squared-Correlation Bias."""
    config = SimulationConfig(
        (1, 2, 4),
        {"a": 2, "b": 3, "c": 4},
        (800, 1200, 1800),
        missing_rate=0.15,
        clustered=True,
        seed=33,
    )
    truth = draw_parameters(config)
    rng = np.random.default_rng(133)
    a, b = np.triu_indices(3, 1)
    rho, variance, covariance, kernels = [], [], [], []

    for _ in range(160):
        sample = simulate_responses(truth, config, rng)
        stage = fit_first_stage(duplicate_within_psu(sample))
        rho.append(stage.correlations[:, a, b])
        variance.append(
            stage.pairs["variance"].to_numpy().reshape(len(config.years), -1)
        )
        covariance.append([z[:, 0] @ z[:, 1] for z in stage.cluster_influences])
        kernels.append(stage.kernels[:, a, b])

    centered = rho - np.mean(rho, axis=0)
    correction = len(rho) / (len(rho) - 1)
    variance_errors = variance - correction * centered**2
    covariance_errors = covariance - correction * centered[:, :, 0] * centered[:, :, 1]

    for errors in (variance_errors, covariance_errors):
        mc_se = errors.std(axis=0, ddof=1) / np.sqrt(len(rho))
        assert np.all(abs(errors.mean(axis=0)) < 3.5 * mc_se)

    target = truth.R[:, a, b] ** 2
    raw_bias = (np.square(rho) - target).mean()
    corrected_bias = (kernels - target).mean()
    assert abs(corrected_bias) < abs(raw_bias)


def test_pair_influence_alignment(
    simulated_survey: Survey, first_stage: FirstStage
) -> None:
    """Preserve Pair Identity With Permuted Items and an Omitted Pair."""
    survey = simulated_survey
    years = [int(first_stage.years[0])]
    pairs = fit_correlations(
        pairwise_margins(survey), first_stage.thresholds, influences=True
    )
    people = cluster_membership(survey)
    full = correlation_influences(survey, people, pairs, ("a", "b", "c"), years)
    subset = pairs.filter(pl.col("item_b") == "c").reverse()
    reordered = correlation_influences(survey, people, subset, ("c", "a", "b"), years)
    np.testing.assert_allclose(reordered[0][:, :2], full[0][:, [1, 2]])
    assert np.all(reordered[0][:, 2] == 0)


def test_scale_sandwich_observed_information() -> None:
    """Match the Log-Likelihood Curvature in Cut, Location, and Log-Variance Coordinates."""
    theta = np.array([-1.2, -0.25, 0.8, 0.43, -0.4])
    counts = np.array([3.5, 11.0, 23.5, 7.0])

    def log_masses(point: np.ndarray) -> np.ndarray:
        cuts, mu, s = point[:-2], point[-2], point[-1]
        return np.log(np.diff(np.r_[0, ndtr((cuts - mu) * np.exp(-s / 2)), 1]))

    step = 1e-4
    directions = np.eye(len(theta)) * step
    expected = np.array(
        [
            [
                counts
                @ (
                    log_masses(theta + a - b)
                    + log_masses(theta - a + b)
                    - log_masses(theta + a + b)
                    - log_masses(theta - a - b)
                )
                / (4 * step**2)
                for b in directions
            ]
            for a in directions
        ]
    )
    standardized = (theta[:-2] - theta[-2]) * np.exp(-theta[-1] / 2)
    _, information = _cell_derivatives(standardized, theta[-1], counts)
    np.testing.assert_allclose(information, expected, atol=2e-6)


def test_sandwich_matches_cluster_perturbations(
    simulated_survey: Survey, first_stage: FirstStage
) -> None:
    """Propagate PSU Weight Perturbations Through the Closed-Form Ternary Scale."""
    sample = simulated_survey.responses.filter(item="a").join(
        simulated_survey.respondents,
        on=["year", "respondent_id"],
        validate="m:1",
    )
    totals = (
        sample.group_by("year", "stratum", "psu")
        .agg(
            pl.col("weight")
            .filter(pl.col("response") == category)
            .sum()
            .alias(str(category))
            for category in range(1, 4)
        )
        .sort("year", "stratum", "psu")
    )

    def log_width(counts: np.ndarray) -> np.ndarray:
        cumulative = counts.cumsum(axis=1)[:, :2] / counts.sum(axis=1, keepdims=True)
        cuts = ndtri(cumulative)
        return 2 * np.log(cuts[:, 1] - cuts[:, 0])

    annual_variance = []
    step = 1e-4

    for group in totals.partition_by("year", maintain_order=True):
        cells = group.select("1", "2", "3").to_numpy()
        margin = cells.sum(axis=0)
        influence = (
            log_width(margin + step * cells) - log_width(margin - step * cells)
        ) / (2 * step)
        strata = group["stratum"].to_numpy()
        variance = 0.0

        for name in np.unique(strata):
            scores = influence[strata == name]
            variance += (
                scores.size * scores.var(ddof=1) if len(scores) > 1 else scores[0] ** 2
            )

        annual_variance.append(variance)

    # every post-base log variance subtracts its own log width from the same base width
    expected = annual_variance[0] + np.diag(annual_variance[1:])
    indices = np.flatnonzero(first_stage.scales["item"].to_numpy() == "a")
    np.testing.assert_allclose(
        first_stage.covariance[np.ix_(indices, indices)], expected, rtol=1e-7
    )

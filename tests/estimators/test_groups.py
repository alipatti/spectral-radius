from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

from polarization.data.design import prepare_years
from polarization.data.simulated import CLUSTERED, SimulationConfig, simulate
from polarization.data.survey import Survey
from polarization.estimators.correction import Correction, corrected_draws
from polarization.estimators.first_stage import FirstStage, fit_first_stage
from polarization.estimators.groups import (
    MISSING,
    _fit_means,
    _labels,
    fit_groups,
    fit_item_means,
)
from polarization.estimators.thresholds import fit_thresholds
from polarization.estimators.two_stage import fit_walk
from polarization.reporting import group_draws

SHARES = np.array([0.5, 0.3, 0.2])


def _expected_counts(cuts: np.ndarray, shares: np.ndarray) -> np.ndarray:
    means = np.array([0.4, -0.2, -0.7])
    means -= shares @ means
    spread = np.sqrt(1 - shares @ means**2)
    bounds = np.r_[-np.inf, cuts, np.inf]
    probabilities = np.diff(norm.cdf((bounds - means[:, None]) / spread), axis=1)
    return 1e4 * shares[:, None] * probabilities


@pytest.mark.parametrize("cuts", [np.array([0.3]), np.array([-1.0, 0.2, 0.9])])
def test_recover_group_means(cuts: np.ndarray) -> None:
    """Recover Centered Means From Exact Expected Counts, Binary Items Included."""
    fit = fit_item_means(cuts, _expected_counts(cuts, SHARES), SHARES)
    means = np.array([0.4, -0.2, -0.7])
    np.testing.assert_allclose(fit.means, means - SHARES @ means, atol=1e-6)
    assert fit.cells.shape == (3, len(cuts) + 1, 3)


def test_mean_derivatives_match_refits() -> None:
    """Match the Cut and Share Derivatives of the Means to Central Differences."""
    cuts = np.array([-1.0, 0.2, 0.9])
    counts = _expected_counts(cuts, SHARES) * np.array([[1.1], [0.9], [1.0]])
    fit = fit_item_means(cuts, counts, SHARES)
    step = 1e-3

    def difference(change: np.ndarray, shares: bool) -> np.ndarray:
        def refit(sign: int) -> np.ndarray:
            moved = sign * step * change
            arguments = (cuts, SHARES + moved) if shares else (cuts + moved, SHARES)
            return fit_item_means(arguments[0], counts, arguments[1]).means

        return (refit(1) - refit(-1)) / (2 * step)

    by_cuts = np.column_stack([difference(e, False) for e in np.eye(3)])
    by_shares = np.column_stack([difference(e, True) for e in np.eye(3)])
    np.testing.assert_allclose(fit.cuts, by_cuts, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(fit.shares, by_shares, rtol=1e-4, atol=1e-6)


def test_group_influences_match_cluster_perturbations(
    simulated_survey: Survey, first_stage: FirstStage
) -> None:
    """Match Shares' and Means' Influences, Cut Noise Included, to Weight Refits.

    Scaling one cluster's weights moves every year's pooled cuts, so the
    derivative of the first year's means includes their cut noise. Influence
    rows center within strata, so the refits do too.
    """
    designs = prepare_years(simulated_survey)
    design = designs[0]
    fit = fit_groups(simulated_survey, first_stage, "party")[0]
    labels = _labels(simulated_survey, "party", design)
    index = np.array([fit.groups.index(g) for g in labels])
    stratum = np.flatnonzero(design.strata == design.strata[0]).tolist()
    step = 1e-4

    def refit(cluster: int, scale: float) -> np.ndarray:
        factors = np.where(design.clusters == cluster, scale, 1.0)
        perturbed = (design.reweighted(factors), *designs[1:])
        shares, fits = _fit_means(
            perturbed[0], fit_thresholds(perturbed), index, len(fit.groups)
        )
        return np.r_[shares, np.column_stack([f.means for f in fits]).ravel()]

    derivatives = np.array(
        [(refit(c, 1 + step) - refit(c, 1 - step)) / (2 * step) for c in stratum]
    )
    size = len(stratum)
    expected = (derivatives - derivatives.mean(axis=0)) * np.sqrt(size / (size - 1))
    actual = np.hstack((fit.share_influences, fit.influences))[stratum]
    np.testing.assert_allclose(actual, expected, atol=1e-5 * np.abs(expected).max())


def _between_trace(
    log_scales: np.ndarray, shares: np.ndarray, means: np.ndarray, *, included
) -> dict[str, np.ndarray]:
    weights = np.where(included, shares, 0)[..., None]
    return {"trace": (weights * means**2).sum(axis=(-2, -1))}


@pytest.mark.parametrize(
    "correction",
    ["iterated", "bootstrap", pytest.param("jackknife", marks=pytest.mark.slow)],
)
def test_unrelated_party_centers_on_zero(correction: Correction) -> None:
    """Center the Corrected Between Variance Near Zero When Party Is Unrelated."""
    config = SimulationConfig(
        years=(2000, 2002, 2005, 2006),
        items={"c": 2, "a": 3, "b": 4},
        respondents_per_year=400,
        missing_rate=0.1,
        design=CLUSTERED,
        party_correlation=(0.0, 0.0),
    )
    rng = np.random.default_rng(4)
    plug_in, corrected = [], []

    for seed in range(40):
        survey, truth = simulate(replace(config, seed=seed))
        assert np.all(truth.between == 0)
        stage = fit_first_stage(survey, correction=correction)

        for fit in fit_groups(survey, stage, "party"):
            statistic = lambda s, p, d, fit=fit: _between_trace(
                s, p, d, included=fit.included
            )
            plug_in.append(statistic(None, fit.shares, fit.means)["trace"])
            draws = corrected_draws(
                statistic,
                np.zeros((1000, len(fit.means.T))),
                fit.estimates,
                rng,
                correction,
                stage.coefficients,
            )
            corrected.append(draws["trace"].mean())

    # years within a replication are correlated, so take the se across them
    corrected = np.array(corrected).reshape(40, -1)
    replication_means = corrected.mean(axis=1)
    standard_error = replication_means.std(ddof=1) / np.sqrt(len(replication_means))
    assert np.mean(plug_in) > 10 * standard_error
    assert abs(replication_means.mean()) < 3 * standard_error


def test_small_groups_stay_out_of_between(
    simulated_survey: Survey, first_stage: FirstStage
) -> None:
    """Fit Rare Groups but Leave Them Out of the Between Covariance."""
    for fit in fit_groups(simulated_survey, first_stage, "party"):
        missing = fit.groups.index(MISSING)
        moved = fit.means.copy()
        moved[missing] += 1
        assert not fit.included[missing]
        np.testing.assert_array_equal(
            fit.between(fit.shares, moved), fit.between(fit.shares, fit.means)
        )


def test_shares_add_up(simulated_survey: Survey, first_stage: FirstStage) -> None:
    """Split Every Draw's Squared Norm Into Shares That Sum to One."""
    fit = fit_walk(first_stage, np.random.default_rng(1), hyper_draws=128)
    groups = {"party": fit_groups(simulated_survey, first_stage, "party")}
    draws = group_draws(fit, groups, np.random.default_rng(2), 50)
    wide = draws.pivot("estimand", index=["grouping", "year", "draw"], values="value")
    total = wide["between_share"] + wide["within_share"] + wide["cross_share"]
    np.testing.assert_allclose(total, 1)

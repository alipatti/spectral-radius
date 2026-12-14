from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

from polarization.data.simulated import CLUSTERED, SimulationConfig, simulate
from polarization.data.survey import Survey
from polarization.estimators.first_stage import FirstStage, fit_first_stage
from polarization.estimators.groups import MISSING, fit_groups, fit_item_means
from polarization.estimators.two_stage import fit_walk
from polarization.reporting import group_draws


@pytest.mark.parametrize("cuts", [np.array([0.3]), np.array([-1.0, 0.2, 0.9])])
def test_recover_group_means(cuts: np.ndarray) -> None:
    """Recover Centered Means From Exact Expected Counts, Binary Items Included."""
    shares = np.array([0.5, 0.3, 0.2])
    means = np.array([0.4, -0.2, -0.7])
    means -= shares @ means
    spread = np.sqrt(1 - shares @ means**2)
    bounds = np.r_[-np.inf, cuts, np.inf]
    probabilities = np.diff(norm.cdf((bounds - means[:, None]) / spread), axis=1)
    fitted, influence = fit_item_means(
        cuts, 1e4 * shares[:, None] * probabilities, shares
    )
    np.testing.assert_allclose(fitted, means, atol=1e-6)
    assert influence.shape == (3, len(cuts) + 1, 3)


def test_unrelated_party_centers_on_zero() -> None:
    """Center the Corrected Between Variance Near Zero When Party Is Unrelated."""
    config = SimulationConfig(
        years=(2000, 2002, 2005, 2006),
        items={"c": 2, "a": 3, "b": 4},
        respondents_per_year=400,
        missing_rate=0.1,
        design=CLUSTERED,
        party_correlation=(0.0, 0.0),
    )
    plug_in, corrected = [], []

    for seed in range(40):
        survey, truth = simulate(replace(config, seed=seed))
        assert np.all(truth.between == 0)

        for fit in fit_groups(survey, fit_first_stage(survey), "party"):
            plug_in.append(fit.plug_in(fit.means).diagonal())
            corrected.append(fit.between.diagonal())

    # entries within a replication are correlated, so take the se across them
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
        assert MISSING in fit.groups
        assert not fit.included[fit.groups.index(MISSING)]
        assert fit.weights[fit.groups.index(MISSING)] == 0


def test_shares_add_up(simulated_survey: Survey, first_stage: FirstStage) -> None:
    """Split Every Draw's Squared Norm Into Shares That Sum to One."""
    fit = fit_walk(first_stage, np.random.default_rng(1), hyper_draws=128)
    groups = {"party": fit_groups(simulated_survey, first_stage, "party")}
    draws = group_draws(fit, groups, np.random.default_rng(2), 50)
    wide = draws.pivot("estimand", index=["grouping", "year", "draw"], values="value")
    total = wide["between_share"] + wide["within_share"] + wide["cross_share"]
    np.testing.assert_allclose(total, 1)

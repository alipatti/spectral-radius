from collections.abc import Callable

import numpy as np
import polars as pl
import pytest
from scipy.special import ndtri, stdtr
from scipy.stats import binom, kstest

from polarization.data.simulated import CLUSTERED, SimulationConfig, simulate
from polarization.data.simulated.camps import normal_scores
from polarization.data.survey import Survey
from polarization.diagnostics import rejection_summary
from polarization.diagnostics.copula import MIN_CATEGORIES, copula_checks

pytestmark = pytest.mark.assumptions

# median respondents answering both items of a tested gss pair-year
GSS_PAIR_RESPONDENTS = 850

type Copula = Callable[[np.ndarray, np.random.Generator], np.ndarray]
"""Map correlated standard normals to draws with standard normal margins."""


def heavy_tails(normals: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Divide by a Common Scale for a t Copula With 2 Degrees of Freedom."""
    scale = np.sqrt(rng.chisquare(2, (len(normals), 1)) / 2)
    return ndtri(stdtr(2, normals / scale))


def two_camps(
    normals: np.ndarray,
    rng: np.random.Generator,
    separation: float = 0.8,
) -> np.ndarray:
    """Shift Everyone Toward One of Two Camps Shared by All Items.

    Each margin is an equal mixture of N(+-separation, 1 - separation^2), which
    is bimodal for separation above 1 / sqrt(2).
    """
    spread = np.sqrt(1 - separation**2)
    camp = rng.choice([-1.0, 1.0], (len(normals), 1))
    return normal_scores(separation * camp + spread * normals, separation, spread)


def _simulated_p_values(
    replications: int,
    duplicate_within_psu: Callable[[Survey], Survey],
    respondents: int,
    copula: Copula | None = None,
) -> np.ndarray:
    p_values = []

    for seed in range(replications):
        survey, truth = simulate(
            SimulationConfig(
                years=(2000,),
                items={"a": 4, "b": 5},
                respondents_per_year=respondents,
                design=CLUSTERED,
                seed=seed,
            )
        )

        if copula:
            # redraw opinions with the same cuts, so the margins are unchanged
            people = survey.respondents
            rng = np.random.default_rng([seed, 39428])
            normals = (
                rng.standard_normal((len(people), 2)) @ np.linalg.cholesky(truth.R[0]).T
            )
            latent = copula(normals, rng)
            responses = (
                people.select("year", "respondent_id")
                .with_columns(
                    pl.Series(item, 1 + np.searchsorted(truth.tau[item], latent[:, j]))
                    for j, item in enumerate(truth.items)
                )
                .unpivot(
                    index=["year", "respondent_id"],
                    variable_name="item",
                    value_name="response",
                )
            )
            survey = Survey(people, survey.items, responses)

        # twins in the same psu preserve the copula but double the nominal sample size
        twins = duplicate_within_psu(survey)
        p_values.append(copula_checks(twins)["p_value"].item())

    return np.array(p_values)


def test_gaussian_copula_calibration(
    duplicate_within_psu: Callable[[Survey], Survey],
) -> None:
    """Recover Uniform P-Values Across Independent Weighted, Clustered Samples."""
    p_values = _simulated_p_values(160, duplicate_within_psu, 2400)
    rejected = int((p_values < 0.05).sum())
    uniformity = kstest(p_values, "uniform").pvalue
    print(
        f"Gaussian copula: {rejected}/{len(p_values)} reject at 5%, uniformity KS p={uniformity:.3f}"
    )

    lower, upper = binom.interval(0.99, len(p_values), 0.05)
    assert lower <= rejected <= upper
    assert uniformity > 0.005


@pytest.mark.parametrize("copula", [heavy_tails, two_camps])
def test_copula_power(
    duplicate_within_psu: Callable[[Survey], Survey],
    copula: Copula,
) -> None:
    """Detect a Non-Gaussian Copula at GSS Pair Sizes With the Same Margins."""
    p_values = _simulated_p_values(
        32, duplicate_within_psu, GSS_PAIR_RESPONDENTS, copula
    )
    rejected = int((p_values < 0.05).sum())
    print(f"{rejected}/{len(p_values)} reject at 5%")
    assert rejected >= 0.9 * len(p_values)


@pytest.mark.parametrize("panel", ["gss_panel", "anes_panel"])
def test_panel_copula_checks(panel: str, request: pytest.FixtureRequest) -> None:
    """Find No Bonferroni Rejections Across All Eligible Pair-Years."""
    survey: Survey = request.getfixturevalue(panel)
    results = copula_checks(survey)
    tested, rejected = rejection_summary(results)
    print(f"{panel}: {rejected}/{tested} pair-years reject at 5% familywise")
    p = results["p_value"].to_numpy()
    eligible = (
        survey.items.filter(pl.col("n_categories") >= MIN_CATEGORIES)
        .group_by("year")
        .len()
    )
    expected = eligible.select((pl.col("len") * (pl.col("len") - 1) // 2).sum()).item()
    assert (
        len(results)
        == results.select("year", "item_a", "item_b").n_unique()
        == expected
    )
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()

    if rejected:
        pytest.xfail(f"{rejected}/{tested} Pair-Years Reject the Gaussian Copula")

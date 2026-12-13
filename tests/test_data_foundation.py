from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from dataframely.exc import ValidationError
from polars.testing import assert_frame_equal
from scipy.special import ndtr

from polarization.data.margins import (
    PairwiseMargins,
    UnivariateMargins,
    pairwise_margins,
    univariate_margins,
)
from polarization.data.simulated import (
    SimulationConfig,
    draw_parameters,
    simulate,
    simulate_responses,
)
from polarization.data.survey import Survey


@pytest.fixture
def survey() -> Survey:
    """Include Rotating Items, Reused IDs, and Missing Answers."""
    people = pl.DataFrame(
        {
            "year": [1990, 1990, 1990, 1992, 1994],
            "respondent_id": [1, 2, 3, 1, 1],
            "weight": [1.0, 2.0, 3.0, 10.0, 0.1],
        }
    ).with_columns(
        pl.lit(None, pl.String).alias(col) for col in ("stratum", "psu", "form")
    )
    items = pl.DataFrame(
        {
            "year": [1990, 1990, 1992, 1992, 1992, 1994, 1994],
            "item": ["a", "b", "a", "b", "c", "a", "c"],
            "n_categories": [2, 3, 2, 3, 4, 2, 4],
        }
    ).with_columns(
        pl.lit(None, pl.String).alias(col) for col in ("label", "text", "topic")
    )
    answers = pl.DataFrame(
        {
            "year": [1990, 1990, 1990, 1992, 1992],
            "respondent_id": [1, 1, 2, 1, 1],
            "item": ["b", "a", "a", "a", "b"],
            "response": [3, 1, 1, 2, 1],
        }
    )
    return Survey(people, items, answers)


@pytest.mark.parametrize("table", ["respondents", "items", "responses"])
def test_reject_duplicate_key(survey: Survey, table: str) -> None:
    """Reject Duplicates in Each Composite Key."""
    frame = getattr(survey, table)

    with pytest.raises(ValidationError):
        replace(survey, **{table: pl.concat([frame, frame.head(1)])})


@pytest.mark.parametrize("weight", [0.0, -1.0, float("nan"), float("inf")])
def test_reject_invalid_weights(survey: Survey, weight: float) -> None:
    """Require Positive Finite Weights."""
    with pytest.raises(ValidationError):
        replace(
            survey, respondents=survey.respondents.with_columns(weight=pl.lit(weight))
        )


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("respondent_id", 9, "Matching Respondent"),
        ("item", "c", "Item-Year"),
        ("response", 4, "Exceeds"),
    ],
)
def test_validate_response_links(
    survey: Survey, column: str, value: int | str, message: str
) -> None:
    """Check Response Values Against the Linked Survey Tables."""
    bad = survey.responses.head(1).with_columns(
        pl.lit(value, survey.responses.schema[column]).alias(column)
    )

    with pytest.raises(ValueError, match=message):
        replace(survey, responses=bad)


def test_validate_category_invariance(survey: Survey) -> None:
    """Require Stable Category Counts Within Item."""
    items = survey.items.with_columns(
        n_categories=pl.col("n_categories") + (pl.col("year") == 1994)
    )

    with pytest.raises(ValueError, match="Varies Within Item"):
        replace(survey, items=items)


def test_balanced(survey: Survey) -> None:
    """Use Fielding Across All Years in the Requested Window."""
    balanced = survey.balanced(1991)
    assert balanced.respondents["year"].to_list() == [1992, 1994]
    assert sorted(balanced.items["item"].to_list()) == ["a", "a", "c", "c"]
    assert balanced.responses.select("year", "item").rows() == [(1992, "a")]


def test_balance_before_rotation(survey: Survey) -> None:
    """Keep Items That Rotate Out After the Inclusive End Year."""
    balanced = survey.balanced(1990, 1992)
    assert set(balanced.respondents["year"]) == {1990, 1992}
    assert set(balanced.items["item"]) == {"a", "b"}
    assert balanced.responses.equals(survey.responses)


def test_univariate_margins(survey: Survey) -> None:
    """Count Each Answer With Its Respondent's Year-Normalized Weight."""
    counts = UnivariateMargins.validate(univariate_margins(survey))
    assert counts.rows() == [
        (1990, "a", 1, 2, 1.5),
        (1990, "b", 3, 1, 0.5),
        (1992, "a", 2, 1, 1.0),
        (1992, "b", 1, 1, 1.0),
    ]


def test_pairwise_margins(survey: Survey) -> None:
    """Count Only Jointly Observed Answers in Lexical Item Order."""
    counts = PairwiseMargins.validate(pairwise_margins(survey))
    assert counts.rows() == [
        (1990, "a", "b", 1, 3, 1, 0.5),
        (1992, "a", "b", 2, 1, 1, 1.0),
    ]


def test_empty_margins(survey: Survey) -> None:
    """Keep Both Margin Schemas When No One Answered."""
    empty = replace(survey, responses=survey.responses.clear())
    assert_frame_equal(univariate_margins(empty), UnivariateMargins.create_empty())
    assert_frame_equal(pairwise_margins(empty), PairwiseMargins.create_empty())


@pytest.fixture
def config() -> SimulationConfig:
    return SimulationConfig(
        years=(1990, 1991, 1994),
        items={"c": 4, "a": 2, "b": 3},
        respondents_per_year=12000,
        delta_bar=0.03,
        omega=0.1,
        psi=0.07,
        seed=17,
    )


def test_parameter_normalization(config: SimulationConfig) -> None:
    """Fix Base-Year Means and Log Scales at Zero."""
    truth = draw_parameters(config)
    assert np.all(truth.mu[0] == 0)
    assert np.all(truth.s[0] == 0)


def test_true_correlations(config: SimulationConfig) -> None:
    """Generate Valid Drifting Correlation Matrices."""
    R = draw_parameters(config).R
    assert np.allclose(R, R.transpose(0, 2, 1))
    assert np.all(np.diagonal(R, axis1=1, axis2=2) == 1)
    assert np.all(np.linalg.eigvalsh(R) > 0)
    assert not np.array_equal(R[0], R[1])


def test_walk_uses_elapsed_years(config: SimulationConfig) -> None:
    """Recover the Gap-Scaled Drift Exactly at Zero Dispersion."""
    truth = draw_parameters(replace(config, omega=0, psi=0))
    elapsed = np.subtract(truth.years, truth.years[0])[:, None]
    assert np.allclose(truth.s, elapsed * config.delta_bar)


def test_simulated_probabilities(config: SimulationConfig) -> None:
    """Match Each Year's Ordered Probit Margins."""
    survey, truth = simulate(config)
    counts = univariate_margins(survey)

    for t, year in enumerate(truth.years):
        for j, item in enumerate(truth.items):
            cells = counts.filter(year=year, item=item).sort("response")
            z = (truth.tau[item] - truth.mu[t, j]) / np.exp(truth.s[t, j] / 2)
            p = np.diff(np.r_[0, ndtr(z), 1])
            n = config.sample_sizes[t]
            assert np.all(
                np.abs(cells["n"].to_numpy() / n - p) < 5 * np.sqrt(p * (1 - p) / n)
            )


def test_simulated_design(config: SimulationConfig) -> None:
    """Assign Repeated PSU Labels and Unequal Weights Under Clustering."""
    survey, _ = simulate(
        replace(config, respondents_per_year=(40, 60, 80), clustered=True)
    )
    people = survey.respondents
    assert people["psu"].null_count() == 0
    assert people.filter(year=1990)["psu"].n_unique() == 2
    assert people["weight"].n_unique() > 1


def test_missing_answers_keep_fielded_items(config: SimulationConfig) -> None:
    """Preserve the Fielding and Respondent Rosters Under Complete Missingness."""
    survey, truth = simulate(replace(config, respondents_per_year=10, missing_rate=1))
    assert survey.respondents.height == 30
    assert survey.items.height == 9
    assert survey.responses.is_empty()
    assert np.array_equal(truth.s, draw_parameters(config).s)


def test_standardized_walk_innovations(config: SimulationConfig) -> None:
    """Recover Independent Unit Innovations From the True Departure-Year Kernel."""
    config = replace(config, years=tuple(range(1900, 2400, 2)), omega=0.03)
    truth = draw_parameters(config)
    h = np.diff(truth.years)
    centered = np.diff(truth.s, axis=0) - h[:, None] * truth.delta[:, None]
    residual = centered / (config.omega * np.sqrt(h[:, None]))
    kernel = np.linalg.cholesky(truth.R[:-1] ** 2)
    whitened = np.linalg.solve(kernel, residual[:, :, None]).squeeze(-1)
    common = (truth.delta - truth.delta_bar) * np.sqrt(h) / truth.psi
    innovations = np.column_stack([whitened, common])
    assert np.max(np.abs(innovations.mean(axis=0))) < 0.22
    assert np.allclose(np.cov(innovations.T), np.eye(innovations.shape[1]), atol=0.30)


def test_resample_fixed_truth(config: SimulationConfig) -> None:
    """Reproduce Independent Response Draws From One Fixed Truth."""
    config = replace(config, respondents_per_year=80)
    truth = draw_parameters(config)
    rng = np.random.default_rng(19)
    first = simulate_responses(truth, config, rng)
    second = simulate_responses(truth, config, rng)
    repeated = simulate_responses(truth, config, np.random.default_rng(19))
    assert_frame_equal(first.responses, repeated.responses)
    assert not first.responses.equals(second.responses)

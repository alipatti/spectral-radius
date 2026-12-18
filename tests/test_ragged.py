from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from polarization.cache import cached_fit
from polarization.data.survey import Survey
from polarization.estimators.groups import fit_groups
from polarization.latent import LatentFit
from polarization.reporting import estimand_draws
from polarization.specification import BASELINE, Spec, fit, prepare


@pytest.fixture
def rotating(simulated_survey: Survey) -> Survey:
    """Give Each Year Its Own Items and Vary the Number of Items."""
    keep = (pl.col("year") != 2002) | (pl.col("item") != "b")
    name = pl.format("{}_{}", "year", "item")
    return replace(
        simulated_survey,
        items=simulated_survey.items.filter(keep).with_columns(item=name),
        responses=simulated_survey.responses.filter(keep).with_columns(item=name),
        census=True,
    )


def test_window(rotating: Survey) -> None:
    """Keep Every Item-Year Inside the Inclusive Window."""
    spec = Spec(start=2002, end=2005, balanced=False)
    panel = prepare(rotating, spec)
    for table in ("items", "respondents", "responses", "groups"):
        expected = getattr(rotating, table).filter(
            pl.col("year").is_between(2002, 2005)
        )
        assert_frame_equal(getattr(panel, table), expected)

    assert prepare(rotating, replace(spec, balanced=True)).items.is_empty()


def test_concentration(rotating: Survey) -> None:
    """Match Each Year's Separate Census Fit and Label Its Pairs."""
    rng = np.random.default_rng(8)
    result = fit(rotating, Spec(balanced=False), rng)
    assert result.posterior is None
    assert np.isnan(result.projection_distances).all()
    draws = estimand_draws(result, rng, 4).drop_nulls("value")
    assert set(draws["estimand"]) == {"concentration"}
    stage = result.first_stage
    groups = {"party": fit_groups(rotating, stage, "party")}
    latent = LatentFit.from_fit(result, rotating, groups, rng)
    assert latent.variances.height == rotating.items.height

    for year, kernel in zip(stage.years.tolist(), stage.kernels, strict=True):
        single = fit(rotating.window(year, year), BASELINE, rng)
        expected = single.first_stage.kernels[0].corrected("iterated")
        np.testing.assert_allclose(draws.filter(year=year)["value"], expected.mean())
        np.testing.assert_allclose(
            latent.correlation(year, kernel.items) ** 2, expected
        )
        assert set(latent.group_means.filter(year=year)["item"]) == set(kernel.items)
        assert set(latent.between.filter(year=year)["item_a"]) == set(kernel.items)
        assert latent.thresholds(kernel.items[0]).size


def test_partial_overlap(simulated_survey: Survey) -> None:
    """Require Common Walk Coordinates Even With Enough Ordered Observations."""
    keep = (pl.col("year") != 2002) | (pl.col("item") != "c")
    survey = replace(
        simulated_survey,
        items=simulated_survey.items.filter(keep),
        responses=simulated_survey.responses.filter(keep),
    )
    result = fit(survey, Spec(balanced=False), np.random.default_rng(0))
    assert result.first_stage.scales.values.size == 6
    assert result.posterior is None


def test_balanced_panel(simulated_survey: Survey) -> None:
    """Preserve All Draws When the Item Intersection Drops Nothing."""

    def draws(spec: Spec) -> pl.DataFrame:
        rng = np.random.default_rng(2)
        result = fit(
            simulated_survey,
            spec,
            rng,
            hyper_draws=128,
        )
        assert result.posterior is not None
        return estimand_draws(result, rng, 32)

    assert_frame_equal(draws(BASELINE), draws(Spec(balanced=False)), check_exact=True)


def test_separated_group(rotating: Survey, tmp_path: Path) -> None:
    """Skip the Entire Grouping When a Later Year Separates."""
    keys = ["year", "respondent_id"]
    answers = rotating.responses.filter(item="2005_c", response=1)
    groups = rotating.groups.join(
        answers.select(*keys, agrees=True),
        on=keys,
        how="left",
        validate="m:1",
    ).select(
        *keys,
        "grouping",
        group=pl.when(pl.col("year") != 2005)
        .then("group")
        .when("agrees")
        .then(pl.lit("Democrat"))
        .otherwise(pl.lit("Republican")),
    )
    result, fitted = cached_fit(
        "rotating",
        replace(rotating, groups=groups),
        Spec(balanced=False),
        np.random.default_rng(4),
        cache=tmp_path,
    )
    assert not fitted
    assert len(result.first_stage.kernels) == 4

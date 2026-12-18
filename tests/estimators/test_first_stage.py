from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from polarization.data.survey import Survey
from polarization.estimators.correction import Correction
from polarization.estimators.first_stage import FirstStage, fit_first_stage
from polarization.estimators.groups import SeparatedGroupError, fit_groups
from polarization.estimators.two_stage import fit_two_stage


@pytest.mark.parametrize("correction", ["iterated", "bootstrap", "jackknife"])
def test_census(
    simulated_survey: Survey, first_stage: FirstStage, correction: Correction
) -> None:
    """Keep Point Estimates and Eliminate Sampling Error for Any Census."""
    survey = replace(simulated_survey, census=True).balanced()
    assert survey.without(["a"]).census
    stage = fit_first_stage(survey, correction=correction)
    assert stage.correction == correction
    np.testing.assert_allclose(stage.scales.values, first_stage.scales.values)
    np.testing.assert_array_equal(stage.scales.covariance, 0)

    for kernel, sample in zip(stage.kernels, first_stage.kernels, strict=True):
        assert kernel.influences.shape == (0, len(kernel.rho))
        np.testing.assert_array_equal(kernel.variance, 0)
        np.testing.assert_allclose(
            kernel.corrected(correction), sample.corrected("none")
        )


def test_census_groups(simulated_survey: Survey) -> None:
    """Eliminate Sampling Variation in Group Shares and Means."""
    survey = replace(simulated_survey, census=True)
    stage = fit_first_stage(survey)

    for group in fit_groups(survey, stage, "party"):
        assert group.share_influences.size == group.influences.size == 0
        np.testing.assert_array_equal(group.covariance, 0)


def test_separated_group(simulated_survey: Survey, first_stage: FirstStage) -> None:
    """Reject a Cut Whose Group Answers an Item in One Category."""
    keys = ["year", "respondent_id"]
    first = simulated_survey.responses.filter(item="c", response=1)
    groups = simulated_survey.groups.join(
        first.select(*keys, agrees=True), on=keys, how="left"
    ).select(
        *keys,
        "grouping",
        group=pl.when("agrees")
        .then(pl.lit("Democrat"))
        .otherwise(pl.lit("Republican")),
    )

    with pytest.raises(SeparatedGroupError, match="'c'"):
        fit_groups(replace(simulated_survey, groups=groups), first_stage, "party")


@pytest.mark.parametrize(
    ("remove_item", "message"),
    [
        (True, r"1 Missing Item-Year Keys.*\(2002, 'b'\)"),
        (False, r"1 Pairs Without Joint Respondents.*\(2002, 'a', 'b'\)"),
    ],
)
def test_incomplete_survey(
    simulated_survey: Survey, remove_item: bool, message: str
) -> None:
    """Identify the Missing Item-Year or Joint Sample Before Fitting the Walk."""
    survey = simulated_survey
    outside = pl.col("year") != 2002
    item = pl.col("item")
    items = survey.items

    if remove_item:
        keep = outside | (item != "b")
        items = items.filter(keep)
    else:
        first_half = pl.col("respondent_id") < 200
        keep = outside | (item == "c") | ((item == "a") == first_half)

    incomplete = Survey(survey.respondents, items, survey.responses.filter(keep))

    with pytest.raises(ValueError, match=message):
        fit_two_stage(incomplete, np.random.default_rng(0))

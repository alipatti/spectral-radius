import numpy as np
import polars as pl
import pytest

from polarization.data.survey import Survey
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.two_stage import fit_two_stage


def test_joint_kernel_draws(first_stage: FirstStage) -> None:
    """Use Shared Cluster Multipliers and Center Each Squared Pair at Its Kernel."""
    stage = first_stage
    year = 1
    a, b = np.triu_indices(3, 1)
    z = stage.kernels[year].influences
    rho = stage.kernels[year].rho
    variance = (z**2).sum(axis=0)
    assert np.allclose(stage.kernels[year].corrected[a, b], rho**2 - variance)
    factor = stage.kernels[year].multiplier_factor
    np.testing.assert_allclose(factor.T @ factor, z.T @ z)
    multipliers = np.random.default_rng(13).standard_normal((24, len(factor)))
    draws = stage.kernels[year].draw(np.random.default_rng(13), 24)
    expected = (rho + multipliers @ factor) ** 2 - 2 * variance
    assert np.allclose(draws[:, a, b], expected)
    assert np.array_equal(draws, draws.transpose(0, 2, 1))
    assert (draws.diagonal(axis1=1, axis2=2) == 1).all()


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
        fit_two_stage(incomplete)

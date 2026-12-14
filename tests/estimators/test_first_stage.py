import numpy as np
import polars as pl
import pytest

from polarization.data.survey import Survey
from polarization.estimators.sampling import KernelFit
from polarization.estimators.two_stage import fit_two_stage


def test_joint_kernel_draws() -> None:
    """Match the Joint Mean and Covariance of Squared Gaussian Multipliers."""
    a, b = np.triu_indices(3, 1)
    rho = np.array([0.2, 0.3, -0.1])
    factors = np.array([[0.1, 0.2, 0.0], [-0.02, 0.01, 0.15]])
    kernel = KernelFit(a, b, rho, factors, 3)
    covariance = factors.T @ factors
    draws = kernel.draw(np.random.default_rng(13), 50000)
    pairs = draws[:, a, b]
    assert np.allclose(pairs.mean(axis=0), rho**2 - covariance.diagonal(), atol=0.0015)
    assert np.allclose(
        np.cov(pairs.T),
        2 * covariance**2 + 4 * np.outer(rho, rho) * covariance,
        atol=0.0005,
    )
    assert np.allclose(kernel.corrected[a, b], rho**2 - covariance.diagonal())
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
        fit_two_stage(incomplete, np.random.default_rng(0))

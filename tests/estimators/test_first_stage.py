import numpy as np
import polars as pl
import pytest

from polarization.data.survey import Survey
from polarization.estimators.two_stage import fit_two_stage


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

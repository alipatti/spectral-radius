import polars as pl
import pytest

from polarization.data.groups import GROUPING
from polarization.data.survey import Survey


@pytest.fixture(scope="module")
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
    groups = people.select(
        "year",
        "respondent_id",
        grouping=pl.lit("party", GROUPING),
        group=pl.Series(["Democrat", None, "Republican", "Other", "Independent"]),
    )
    return Survey(people, items, answers, groups)

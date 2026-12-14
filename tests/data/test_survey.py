from dataclasses import replace

import polars as pl
import pytest
from dataframely.exc import ValidationError

from polarization.data.survey import Survey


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


@pytest.mark.parametrize(
    ("start", "end", "years", "items", "answers"),
    [
        (1991, None, [1992, 1994], ["a", "c"], [(1992, "a")]),
        (
            1990,
            1992,
            [1990, 1992],
            ["a", "b"],
            [(1990, "b"), (1990, "a"), (1990, "a"), (1992, "a"), (1992, "b")],
        ),
    ],
)
def test_balanced(
    survey: Survey,
    start: int,
    end: int | None,
    years: list[int],
    items: list[str],
    answers: list[tuple[int, str]],
) -> None:
    """Keep Items Fielded in Every Year of the Inclusive Window."""
    panel = survey.balanced(start, end)
    assert sorted(panel.respondents["year"].unique()) == years
    assert sorted(panel.items.select("year", "item").rows()) == [
        (year, item) for year in years for item in items
    ]
    assert sorted(panel.responses.select("year", "item").rows()) == sorted(answers)


def test_without(survey: Survey) -> None:
    """Drop Items From Both Item and Response Tables but Keep Respondents."""
    result = survey.without(["a"])
    assert "a" not in result.items["item"] and "a" not in result.responses["item"]
    assert result.respondents.equals(survey.respondents)
    assert result.responses.height == (survey.responses["item"] != "a").sum()

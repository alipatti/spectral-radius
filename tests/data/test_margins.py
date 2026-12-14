from dataclasses import replace

from polars.testing import assert_frame_equal

from polarization.data.margins import (
    PairwiseMargins,
    UnivariateMargins,
    pairwise_margins,
    univariate_margins,
)
from polarization.data.survey import Survey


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

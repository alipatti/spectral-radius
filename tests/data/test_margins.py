from dataclasses import replace

from polarization.data.margins import pairwise_margins
from polarization.data.survey import Survey


def test_pairwise_margins(survey: Survey) -> None:
    """Count Only Jointly Observed Answers in Lexical Item Order."""
    counts = pairwise_margins(survey)
    assert counts.rows() == [
        (1990, "a", "b", 1, 3, 0.5),
        (1992, "a", "b", 2, 1, 1.0),
    ]


def test_empty_margins(survey: Survey) -> None:
    """Keep the Pair Margin Schema When No One Answered."""
    empty = replace(survey, responses=survey.responses.clear())
    margins = pairwise_margins(empty)
    assert margins.is_empty()
    assert margins.schema == pairwise_margins(survey).schema

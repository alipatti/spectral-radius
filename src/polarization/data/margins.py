import numpy as np
import polars as pl

from polarization.data.design import SurveyYear, prepare_years
from polarization.data.survey import Survey


def pair_counts(design: SurveyYear) -> np.ndarray:
    """Count Weighted Joint Responses in Item-Category Coordinates."""
    indicators = design.indicators.toarray()
    return indicators.T @ (design.weights[:, None] * indicators)


def pairwise_margins(survey: Survey) -> pl.DataFrame:
    """Label Occupied Cells of Each Unordered Pair."""
    schema = {
        "year": pl.Int64,
        "item_a": pl.String,
        "item_b": pl.String,
        "response_a": pl.Int64,
        "response_b": pl.Int64,
        "weight": pl.Float64,
    }
    results = []
    for design in prepare_years(survey):
        weighted = pair_counts(design)
        a, b = np.nonzero(np.triu(weighted, k=1))
        left, right = (
            np.searchsorted(design.offsets[1:], c, side="right") for c in (a, b)
        )
        items = pl.Series(design.items, dtype=pl.String)
        results.append(
            pl.DataFrame(
                {
                    "year": np.full(len(a), design.year, dtype=np.int64),
                    "item_a": items.gather(left),
                    "item_b": items.gather(right),
                    "response_a": a - design.offsets[left] + 1,
                    "response_b": b - design.offsets[right] + 1,
                    "weight": weighted[a, b],
                },
                schema=schema,
            ).sort(list(schema)[1:-1])
        )
    return pl.concat(results) if results else pl.DataFrame(schema=schema)

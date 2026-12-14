import dataframely as dy
import numpy as np
import polars as pl

from polarization.data.design import SurveyYear, prepare_years
from polarization.data.survey import Survey


class UnivariateMargins(dy.Schema):
    year = dy.Int64(primary_key=True)
    item = dy.String(primary_key=True)
    response = dy.Int64(primary_key=True, min=1)
    n = dy.Int64(min=1)
    weight = dy.Float64(min_exclusive=0)


class PairwiseMargins(dy.Schema):
    year = dy.Int64(primary_key=True)
    item_a = dy.String(primary_key=True)
    item_b = dy.String(primary_key=True)
    response_a = dy.Int64(primary_key=True, min=1)
    response_b = dy.Int64(primary_key=True, min=1)
    n = dy.Int64(min=1)
    weight = dy.Float64(min_exclusive=0)

    @dy.rule()
    def ordered_items(cls) -> pl.Expr:
        return pl.col("item_a") < pl.col("item_b")


def univariate_margins(survey: Survey | dict[int, SurveyYear]) -> pl.DataFrame:
    """Count Observed Item Responses With Year-Normalized Weights."""
    results = []
    schema = UnivariateMargins.create_empty().schema
    for year, design in prepare_years(survey).items():
        counts = design.indicators.sum(axis=0)
        columns = np.flatnonzero(counts)
        item = np.searchsorted(design.offsets[1:], columns, side="right")
        weights = design.indicators.T @ design.weights
        results.append(
            pl.DataFrame(
                {
                    "year": np.full(len(columns), year),
                    "item": design.items[item].tolist(),
                    "response": columns - design.offsets[item] + 1,
                    "n": counts[columns].astype(np.int64),
                    "weight": weights[columns],
                },
                schema=schema,
            )
        )
    return pl.concat(results) if results else UnivariateMargins.create_empty()


def pairwise_margins(survey: Survey | dict[int, SurveyYear]) -> pl.DataFrame:
    """Count Joint Responses Once per Unordered Item Pair."""
    results = []
    for year, design in prepare_years(survey).items():
        indicators = design.indicators.toarray()
        counts = indicators.T @ indicators
        weighted = indicators.T @ (design.weights[:, None] * indicators)
        a, b = np.nonzero(np.triu(counts, k=1))
        left, right = (
            np.searchsorted(design.offsets[1:], c, side="right") for c in (a, b)
        )
        results.append(
            pl.DataFrame(
                {
                    "year": np.full(len(a), year, dtype=np.int64),
                    "item_a": design.items[left].tolist(),
                    "item_b": design.items[right].tolist(),
                    "response_a": a - design.offsets[left] + 1,
                    "response_b": b - design.offsets[right] + 1,
                    "n": counts[a, b].astype(np.int64),
                    "weight": weighted[a, b],
                },
                schema=PairwiseMargins.create_empty().schema,
            )
        )
    return (
        pl.concat(results).sort("year", "item_a", "item_b", "response_a", "response_b")
        if results
        else PairwiseMargins.create_empty()
    )

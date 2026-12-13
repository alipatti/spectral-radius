import dataframely as dy
import numpy as np
import polars as pl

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


def _weighted_responses(survey: Survey) -> pl.DataFrame:
    return survey.responses.select("year", "respondent_id", "item", "response").join(
        survey.normalized_respondents().select("year", "respondent_id", "weight"),
        on=["year", "respondent_id"],
        validate="m:1",
    )


def _counts(cells: pl.LazyFrame, keys: list[str]) -> pl.DataFrame:
    return (
        cells.group_by(keys)
        .agg(n=pl.len().cast(pl.Int64), weight=pl.col("weight").sum())
        .sort(keys)
        .collect()
    )


def univariate_margins(survey: Survey) -> pl.DataFrame:
    """Count Observed Item Responses With Year-Normalized Weights."""
    return _counts(_weighted_responses(survey).lazy(), ["year", "item", "response"])


def pairwise_margins(survey: Survey) -> pl.DataFrame:
    """Count Joint Responses Once per Unordered Item Pair."""
    keys = ["year", "item_a", "item_b", "response_a", "response_b"]
    results = []

    for year in _weighted_responses(survey).partition_by("year"):
        cells = year.select("item", "response").unique().sort("item", "response")
        columns = (
            year.select("item", "response")
            .join(
                cells.with_row_index("column"),
                on=["item", "response"],
                validate="m:1",
                maintain_order="left",
            )["column"]
            .to_numpy()
        )
        people, first, rows = np.unique(
            year["respondent_id"].to_numpy(), return_index=True, return_inverse=True
        )
        weights = year["weight"].to_numpy()[first]
        indicators = np.zeros((len(people), cells.height))
        indicators[rows, columns] = 1
        counts = indicators.T @ indicators
        weighted = indicators.T @ (weights[:, None] * indicators)

        # different categories of the same item never co-occur.
        a, b = np.nonzero(np.triu(counts, k=1))
        results.append(
            pl.DataFrame(
                {
                    "item_a": cells["item"].gather(a),
                    "item_b": cells["item"].gather(b),
                    "response_a": cells["response"].gather(a),
                    "response_b": cells["response"].gather(b),
                    "n": counts[a, b].astype(np.int64),
                    "weight": weighted[a, b],
                }
            )
            .with_columns(year=pl.lit(year["year"][0], pl.Int64))
            .select(*keys, "n", "weight")
        )

    return pl.concat(results).sort(keys) if results else PairwiseMargins.create_empty()

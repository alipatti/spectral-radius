import dataframely as dy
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

    for year in _weighted_responses(survey).sort("year").partition_by("year"):
        left = year.lazy().rename({"item": "item_a", "response": "response_a"})
        right = year.lazy().select(
            "respondent_id", item_b="item", response_b="response"
        )
        pairs = left.join(right, on="respondent_id", validate="m:m").filter(
            pl.col("item_a") < pl.col("item_b")
        )
        results.append(_counts(pairs, keys))

    return pl.concat(results) if results else PairwiseMargins.create_empty()

from collections.abc import Collection
from dataclasses import dataclass
from typing import Self

import dataframely as dy
import polars as pl


class Respondents(dy.Schema):
    year = dy.Int64(primary_key=True)
    respondent_id = dy.Int64(primary_key=True)
    weight = dy.Float64(min_exclusive=0)
    stratum = dy.String(nullable=True)
    psu = dy.String(nullable=True)
    form = dy.String(nullable=True)


class Items(dy.Schema):
    year = dy.Int64(primary_key=True)
    item = dy.String(primary_key=True)
    n_categories = dy.Int64(min=2)
    label = dy.String(nullable=True)
    text = dy.String(nullable=True)
    topic = dy.String(nullable=True)


class Responses(dy.Schema):
    year = dy.Int64(primary_key=True)
    respondent_id = dy.Int64(primary_key=True)
    item = dy.String(primary_key=True)
    response = dy.Int64(min=1)


@dataclass(frozen=True)
class Survey:
    """Validate One Source on Construction."""

    respondents: pl.DataFrame
    items: pl.DataFrame
    responses: pl.DataFrame

    def __post_init__(self) -> None:
        """Check Table Schemas and Cross-Table Constraints."""
        Respondents.validate(self.respondents)
        Items.validate(self.items)
        Responses.validate(self.responses)

        counts = self.items.group_by("item").agg(pl.col("n_categories").n_unique())

        if counts.filter(pl.col("n_categories") > 1).height:
            raise ValueError("Category Count Varies Within Item")

        people = ["year", "respondent_id"]

        if self.responses.join(
            self.respondents.select(people), on=people, how="anti", validate="m:m"
        ).height:
            raise ValueError("Response Has No Matching Respondent")

        bounds = self.responses.lazy().join(
            self.items.lazy().select("year", "item", "n_categories"),
            on=["year", "item"],
            how="left",
            validate="m:1",
        )
        missing, invalid = (
            bounds.select(
                pl.col("n_categories").is_null().any(),
                (pl.col("response") > pl.col("n_categories")).any(),
            )
            .collect()
            .row(0)
        )

        if missing:
            raise ValueError("Response Has No Matching Item-Year")

        if invalid:
            raise ValueError("Response Exceeds Category Count")

    def balanced(self, start_year: int, end_year: int | None = None) -> Self:
        """Keep Items Fielded in Every Survey Year in the Inclusive Window."""
        window = pl.col("year") >= start_year

        if end_year is not None:
            window &= pl.col("year") <= end_year

        respondents = self.respondents.filter(window)
        items = self.items.filter(window)
        years = pl.concat([respondents["year"].unique(), items["year"].unique()])
        items = items.filter(pl.len().over("item") == years.n_unique())
        responses = self.responses.filter(window).join(
            items.select("year", "item"),
            on=["year", "item"],
            how="semi",
            validate="m:m",
        )
        return type(self)(respondents, items, responses)

    def without(self, items: Collection[str]) -> Self:
        """Drop Items From Every Year."""
        kept = ~pl.col("item").is_in(list(items))
        return type(self)(
            self.respondents, self.items.filter(kept), self.responses.filter(kept)
        )

    def normalized_respondents(self) -> pl.DataFrame:
        """Normalize Respondent Weights to Mean One Within Year."""
        weight = pl.col("weight")
        return self.respondents.with_columns(weight / weight.mean().over("year"))

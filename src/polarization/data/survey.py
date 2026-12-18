from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Self

import dataframely as dy
import polars as pl

from polarization.data.groups import CUTS, GROUPING, labels

type CutCodes = Mapping[str, tuple[str, Mapping[int, str]]]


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


class Groups(dy.Schema):
    """Assign Every Respondent One Group per Cut, Null When the Answer Is Missing."""

    year = dy.Int64(primary_key=True)
    respondent_id = dy.Int64(primary_key=True)
    grouping = dy.Enum(list(CUTS), primary_key=True)
    group = dy.String(nullable=True)


def design_columns(available: Collection[str] = ()) -> dict[str, pl.Expr]:
    """Keep Available Design Identifiers and Fill Missing Columns With Nulls."""
    return {
        name: pl.col(name).cast(pl.String)
        if name in available
        else pl.lit(None, pl.String)
        for name in ("stratum", "psu", "form")
    }


def recode_groups(
    raw: pl.DataFrame, cut_codes: CutCodes, *, default: str | None = None
) -> pl.DataFrame:
    """Map Each Cut's Raw Codes Onto Shared Group Labels, Preserving Missing Answers."""
    frames = [
        raw.select(
            "year",
            "respondent_id",
            grouping=pl.lit(name, GROUPING),
            group=pl.when(pl.col(column).is_not_null()).then(
                pl.col(column).replace_strict(
                    codes, default=default, return_dtype=pl.String
                )
            ),
        )
        for name, (column, codes) in cut_codes.items()
        if column in raw.columns
    ]
    return pl.concat(frames) if frames else Groups.create_empty()


@dataclass(frozen=True)
class Survey:
    """Validate One Source on Construction."""

    respondents: pl.DataFrame
    items: pl.DataFrame
    responses: pl.DataFrame
    groups: pl.DataFrame = field(default_factory=Groups.create_empty)

    census: bool = field(default=False, kw_only=True)
    """Treat respondents as the entire population, with no sampling variation."""

    def __post_init__(self) -> None:
        """Check Table Schemas and Cross-Table Constraints."""
        Respondents.validate(self.respondents)
        Items.validate(self.items)
        Responses.validate(self.responses)
        Groups.validate(self.groups)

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

        self._validate_groups()

    def _validate_groups(self) -> None:
        """Check Group Labels and That Each Cut Covers All Respondents."""
        people = ["year", "respondent_id"]
        assigned = self.groups.filter(pl.col("group").is_not_null())

        if assigned.join(labels(), on=["grouping", "group"], how="anti").height:
            raise ValueError("Unknown Group Label")

        if self.groups.join(
            self.respondents.select(people), on=people, how="anti", validate="m:m"
        ).height:
            raise ValueError("Group Has No Matching Respondent")

        covered = self.groups.group_by("year", "grouping").len()
        sizes = self.respondents.group_by("year").len("respondents")

        if covered.height != sizes.height * self.groups["grouping"].n_unique():
            raise ValueError("Cut Misses Entire Respondent Year")

        if (
            covered.join(sizes, on="year", validate="m:1")
            .filter(pl.col("len") != pl.col("respondents"))
            .height
        ):
            raise ValueError("Cut Misses Respondents in a Year")

    @classmethod
    def stack(cls, surveys: Sequence[Self]) -> Self:
        """Combine Surveys From Disjoint Years With the Same Sampling Design."""
        (census,) = {survey.census for survey in surveys}
        return cls(
            pl.concat([survey.respondents for survey in surveys]),
            pl.concat([survey.items for survey in surveys]),
            pl.concat([survey.responses for survey in surveys]),
            pl.concat([survey.groups for survey in surveys]),
            census=census,
        )

    def balanced(
        self, start_year: int | None = None, end_year: int | None = None
    ) -> Self:
        """Keep Items Fielded in Every Survey Year in the Inclusive Window."""
        survey = self.window(start_year, end_year)
        years = pl.concat([survey.respondents["year"], survey.items["year"]])
        incomplete = survey.items.filter(pl.len().over("item") != years.n_unique())
        return survey.without(incomplete["item"].unique().to_list())

    def window(
        self, start_year: int | None = None, end_year: int | None = None
    ) -> Self:
        """Keep All Item-Years in the Inclusive Window."""
        if start_year is None and end_year is None:
            return self

        window = pl.lit(True)

        if start_year is not None:
            window &= pl.col("year") >= start_year

        if end_year is not None:
            window &= pl.col("year") <= end_year

        return replace(
            self,
            respondents=self.respondents.filter(window),
            items=self.items.filter(window),
            responses=self.responses.filter(window),
            groups=self.groups.filter(window),
        )

    def without(self, items: Collection[str]) -> Self:
        """Drop Items From Every Year."""
        kept = ~pl.col("item").is_in(list(items))
        return replace(
            self,
            items=self.items.filter(kept),
            responses=self.responses.filter(kept),
        )

    @property
    def groupings(self) -> list[str]:
        """List the Cuts This Source Provides."""
        return self.groups["grouping"].unique().sort().cast(pl.String).to_list()

    def normalized_respondents(self) -> pl.DataFrame:
        """Normalize Respondent Weights to Mean One Within Year."""
        weight = pl.col("weight")
        return self.respondents.with_columns(weight / weight.mean().over("year"))

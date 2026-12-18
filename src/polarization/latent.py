"""Save a Fit's Point Estimates of Latent Moments and Rebuild Them for Any Items.

Everything is in base-year units and centered on the year's mean: A group sits
at its standardized mean, and a response category at the latent mean of its
cell, each scaled by the item's latent standard deviation.
Variances are posterior medians from the walk, and correlations, group means,
and between covariances are first-stage estimates. The between covariances
are corrected for the noise in the group means, which inflates them.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from functools import cached_property
from pathlib import Path
from typing import Self

import numpy as np
import polars as pl
from scipy.stats import truncnorm

from polarization.data.margins import pairwise_margins
from polarization.data.survey import Survey
from polarization.estimands import Estimands, estimands
from polarization.estimators.groups import GroupFits
from polarization.estimators.two_stage import TwoStageFit
from polarization.reporting import (
    between_table,
    correlation_table,
    cut_table,
    group_means_table,
    scale_table,
    variance_draws,
    yearly_summary,
)


@dataclass(frozen=True)
class GroupMeans:
    """Hold the Groups That Enter the Between Covariance, in Base-Year Units."""

    labels: tuple[str, ...]
    means: np.ndarray
    between: np.ndarray
    """Bias-corrected between covariance."""


def _symmetric(
    pairs: pl.DataFrame,
    value: str,
    items: Sequence[str],
    diagonal: float | None = None,
) -> np.ndarray:
    """Fill a Symmetric Matrix Over `items` From a Table of Item Pairs."""
    pairs = pairs.filter(pl.col("item_a").is_in(items), pl.col("item_b").is_in(items))
    entries = {frozenset((item,)): diagonal for item in items} if diagonal else {}
    entries |= {
        frozenset(pair): entry
        for *pair, entry in pairs.select("item_a", "item_b", value).iter_rows()
    }
    return np.array([[entries[frozenset((a, b))] for b in items] for a in items])


@dataclass(frozen=True)
class LatentFit:
    """Look Up One Year's Latent Moments for Any Set of Items."""

    variances: pl.DataFrame
    correlations: pl.DataFrame
    cuts: pl.DataFrame
    locations: pl.DataFrame
    """Each ordered item's latent mean and log variance by year, from its cuts."""
    margins: pl.DataFrame
    """Each item pair's weighted table of responses by year."""
    group_means: pl.DataFrame
    between: pl.DataFrame
    items: pl.DataFrame
    """Each item's latest label, question text, and topic."""

    @classmethod
    def from_fit(
        cls,
        fit: TwoStageFit,
        survey: Survey,
        groups: GroupFits,
        rng: np.random.Generator,
    ) -> Self:
        """Tabulate a Fit to the Prepared `survey` and Its Group Means."""
        stage = fit.first_stage
        return cls(
            yearly_summary(variance_draws(fit, rng)),
            correlation_table(stage),
            cut_table(stage.thresholds),
            scale_table(stage.thresholds),
            pairwise_margins(survey),
            group_means_table(stage, groups),
            between_table(stage, groups, rng),
            survey.items.sort("year")
            .unique("item", keep="last")
            .select("item", "label", "text", "topic")
            .sort("item"),
        )

    def save(self, directory: Path) -> None:
        for table in fields(self):
            getattr(self, table.name).write_parquet(directory / f"{table.name}.parquet")

    @classmethod
    def load(cls, directory: Path) -> Self:
        return cls(
            **{
                table.name: pl.read_parquet(directory / f"{table.name}.parquet")
                for table in fields(cls)
            }
        )

    @cached_property
    def years(self) -> list[int]:
        return self.variances["year"].unique().sort().to_list()

    def log_variances(
        self,
        year: int,
        items: Sequence[str],
        smoothed: bool = True,
    ) -> np.ndarray:
        """Log Variances Relative to the Base Year.

        Smoothed ones are the walk's posterior medians. The others are the
        year's own first-stage estimates, which reproduce its response shares
        at the fixed cuts but exist only for ordered items.
        """
        table, column = (self.variances, "p50") if smoothed else (self.locations, "s")
        values = dict(table.filter(year=year).select("item", column).iter_rows())
        return np.array([values[item] for item in items], dtype=float)

    def scales(
        self,
        year: int,
        items: Sequence[str],
        smoothed: bool = True,
    ) -> np.ndarray:
        """Latent Standard Deviations Relative to the Base Year."""
        return np.exp(self.log_variances(year, items, smoothed) / 2)

    def correlation(self, year: int, items: Sequence[str]) -> np.ndarray:
        return _symmetric(self.correlations.filter(year=year), "rho", items, 1.0)

    def covariance(
        self,
        year: int,
        items: Sequence[str],
        smoothed: bool = True,
    ) -> np.ndarray:
        scales = self.scales(year, items, smoothed)
        return np.outer(scales, scales) * self.correlation(year, items)

    def positions(self, year: int, item: str) -> np.ndarray:
        """Latent Mean of Each Response Category's Cell."""
        cuts = self.cuts.filter(year=year, item=item).sort("cut")["a"].to_numpy()
        bounds = np.r_[-np.inf, cuts, np.inf]

        # categories that no one chose have empty cells
        with np.errstate(invalid="ignore"):
            means = truncnorm.mean(bounds[:-1], bounds[1:])

        return means * self.scales(year, [item])[0]

    def means(self, year: int, items: Sequence[str]) -> np.ndarray:
        """Latent Means Relative to the Base Year."""
        means = dict(self.locations.filter(year=year).select("item", "mu").iter_rows())
        return np.array([means[item] for item in items], dtype=float)

    def thresholds(self, item: str) -> np.ndarray:
        """Cuts in Base-Year Units, the Same in Every Year."""
        return (
            self.cuts.filter(item=item)
            .filter(pl.col("year") == pl.col("year").min())
            .sort("cut")["a"]
            .to_numpy()
        )

    def table(self, year: int, items: tuple[str, str]) -> pl.DataFrame:
        """Each Response Pair's Share, With Responses in the Given Item Order."""
        left, right = sorted(items)
        columns = {left: "response_a", right: "response_b"}
        x, y = (pl.col(columns[item]) for item in items)
        weight = pl.col("weight")
        return self.margins.filter(year=year, item_a=left, item_b=right).select(
            x=x, y=y, share=weight / weight.sum()
        )

    def cells(self, year: int, items: tuple[str, str]) -> pl.DataFrame:
        """Place Each Cell of the Pair's Weighted Table at Its Latent Means."""
        x, y = (
            pl.col(axis).replace_strict(
                dict(enumerate(self.positions(year, item).tolist(), start=1))
            )
            for axis, item in zip("xy", items, strict=True)
        )
        return self.table(year, items).with_columns(x=x, y=y)

    def estimands(
        self,
        year: int,
        items: Sequence[str],
        smoothed: bool = True,
    ) -> Estimands:
        """Evaluate the Headline Functionals on the Items' Covariance."""
        return estimands(
            self.log_variances(year, items, smoothed),
            self.correlation(year, items) ** 2,
        )

    def groups(self, year: int, items: Sequence[str], grouping: str) -> GroupMeans:
        """Collect the Groups That Enter the Between Covariance."""
        means = (
            self.group_means.filter(grouping=grouping, year=year, included=True)
            .pivot("item", index="group", values="mean")
            .select("group", *items)
        )
        between = self.between.filter(grouping=grouping, year=year)
        scales = self.scales(year, items)
        return GroupMeans(
            tuple(means["group"]),
            means.select(items).to_numpy() * scales,
            _symmetric(between, "between", items) * np.outer(scales, scales),
        )

    def labels(self, items: Sequence[str]) -> dict[str, str | None]:
        """Short Label of Each Item, in the Given Order."""
        labels = dict(self.items.select("item", "label").iter_rows())
        return {item: labels[item] for item in items}

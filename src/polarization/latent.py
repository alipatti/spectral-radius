"""Save a Fit's Point Estimates of Latent Moments and Rebuild Them for Any Items.

Positions are centered on the year's mean and measured in base-year units, so
they need no locations: A response category sits at the latent mean of its
cell and a group at its standardized mean, each scaled by the item's latent
standard deviation. Variances are posterior medians from the walk, and
correlations, cuts, and group means are first-stage estimates.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self

import numpy as np
import polars as pl
from scipy.stats import truncnorm

from polarization.data.margins import pairwise_margins
from polarization.data.survey import Survey
from polarization.estimands import Estimands, estimands
from polarization.estimators.groups import GroupFit
from polarization.estimators.two_stage import TwoStageFit
from polarization.reporting import (
    correlation_table,
    cut_table,
    group_means_table,
    variance_draws,
    yearly_summary,
)

FILES = {
    "variances": "variances.csv",
    "correlations": "correlations.csv",
    "cuts": "cuts.csv",
    "margins": "margins.parquet",
    "group_means": "group-means.csv",
    "items": "items.csv",
}


@dataclass(frozen=True)
class Groups:
    """Store Group Means in Base-Year Units With Their Weights in the Between Term."""

    labels: tuple[str, ...]
    weights: np.ndarray
    means: np.ndarray

    @property
    def between(self) -> np.ndarray:
        """Plug-In Between Covariance."""
        return np.einsum("g,gj,gk->jk", self.weights, self.means, self.means)


@dataclass(frozen=True)
class LatentFit:
    """Look Up One Year's Latent Moments for Any Set of Items."""

    variances: pl.DataFrame
    correlations: pl.DataFrame
    cuts: pl.DataFrame
    margins: pl.DataFrame
    group_means: pl.DataFrame
    items: pl.DataFrame
    """Each item's latest label, question text, and topic."""

    @classmethod
    def from_fit(
        cls,
        fit: TwoStageFit,
        survey: Survey,
        groups: dict[str, tuple[GroupFit, ...]],
        rng: np.random.Generator,
    ) -> Self:
        """Tabulate a Fit to the Prepared `survey` and Its Group Means."""
        stage = fit.first_stage
        return cls(
            yearly_summary(variance_draws(fit, rng)),
            correlation_table(stage),
            cut_table(stage.thresholds),
            pairwise_margins(survey),
            group_means_table(groups, stage.items),
            survey.items.sort("year")
            .unique("item", keep="last")
            .select("item", "label", "text", "topic")
            .sort("item"),
        )

    def save(self, directory: Path) -> None:
        for name, file in FILES.items():
            frame: pl.DataFrame = getattr(self, name)
            path = directory / file

            if path.suffix == ".csv":
                frame.write_csv(path)
            else:
                frame.write_parquet(path)

    @classmethod
    def load(cls, directory: Path) -> Self:
        return cls(
            **{
                name: (pl.read_csv if file.endswith(".csv") else pl.read_parquet)(
                    directory / file
                )
                for name, file in FILES.items()
            }
        )

    @cached_property
    def years(self) -> list[int]:
        return self.variances["year"].unique().sort().to_list()

    def scales(self, year: int, items: Sequence[str]) -> np.ndarray:
        """Latent Standard Deviations Relative to the Base Year."""
        log_variances = dict(
            self.variances.filter(year=year).select("item", "p50").iter_rows()
        )
        return np.sqrt(np.exp([log_variances[item] for item in items]))

    def correlation(self, year: int, items: Sequence[str]) -> np.ndarray:
        rho = {
            frozenset(pair): value
            for *pair, value in self.correlations.filter(year=year)
            .select("item_a", "item_b", "rho")
            .iter_rows()
        }
        return np.array(
            [[1.0 if a == b else rho[frozenset((a, b))] for b in items] for a in items]
        )

    def covariance(self, year: int, items: Sequence[str]) -> np.ndarray:
        scales = self.scales(year, items)
        return np.outer(scales, scales) * self.correlation(year, items)

    def estimands(self, year: int, items: Sequence[str]) -> Estimands:
        """Evaluate the Headline Functionals on the Items' Covariance."""
        return estimands(
            2 * np.log(self.scales(year, items)),
            self.correlation(year, items) ** 2,
        )

    def positions(self, year: int, item: str) -> np.ndarray:
        """Latent Mean of Each Response Category's Cell."""
        cuts = self.cuts.filter(year=year, item=item).sort("cut")["a"].to_numpy()
        bounds = np.r_[-np.inf, cuts, np.inf]

        # categories that no one chose have empty cells
        with np.errstate(invalid="ignore"):
            means = truncnorm.mean(bounds[:-1], bounds[1:])

        return means * self.scales(year, [item])[0]

    def cells(self, year: int, items: tuple[str, str]) -> pl.DataFrame:
        """Place Each Cell of the Pair's Weighted Table at Its Latent Means."""
        flipped = items[0] > items[1]
        left, right = sorted(items)
        table = self.margins.filter(year=year, item_a=left, item_b=right)
        a, b = (
            pl.col(f"response_{side}").map_batches(
                lambda r, item=item: pl.Series(self.positions(year, item)[r - 1])
            )
            for side, item in (("a", left), ("b", right))
        )
        x, y = (b, a) if flipped else (a, b)
        weight = pl.col("weight")
        return table.select(x=x, y=y, share=weight / weight.sum())

    def groups(self, year: int, items: Sequence[str], grouping: str) -> Groups:
        """Collect the Groups That Enter the Between Covariance."""
        means = (
            self.group_means.filter(
                grouping=grouping,
                year=year,
                included=True,
            )
            .pivot("item", index=["group", "share"], values="mean")
            .select("group", "share", *items)
        )
        return Groups(
            tuple(means["group"]),
            means["share"].to_numpy(),
            means.select(items).to_numpy() * self.scales(year, items),
        )

    def labels(self, items: Sequence[str]) -> dict[str, str | None]:
        """Short Label of Each Item, in the Given Order."""
        labels = dict(self.items.select("item", "label").iter_rows())
        return {item: labels[item] for item in items}

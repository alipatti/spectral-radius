from dataclasses import dataclass

import numpy as np
import polars as pl

from polarization.data.margins import pairwise_margins
from polarization.data.survey import Survey
from polarization.estimators.correlations import correlation_array, fit_correlations
from polarization.estimators.sampling import (
    annual_clusters,
    cluster_membership,
    correlation_influences,
    sampling_covariance,
)
from polarization.estimators.thresholds import ThresholdFit, fit_thresholds


@dataclass(frozen=True)
class FirstStage:
    """Store Labeled Marginal Estimates and Their Walk Inputs."""

    years: np.ndarray
    items: tuple[str, ...]
    thresholds: ThresholdFit
    pairs: pl.DataFrame
    correlations: np.ndarray
    kernels: np.ndarray
    cluster_influences: tuple[np.ndarray, ...]
    """Stratified Cluster Totals in Upper-Triangle Pair Order for Each Year."""
    scales: pl.DataFrame
    """Index Both Covariance Axes by These Observed (Year, Item) Rows."""
    covariance: np.ndarray

    def draw_kernels(self, t: int, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draw Joint Multiplier Kernels for the Year at Index T."""
        a, b = np.triu_indices(len(self.items), 1)
        influence = self.cluster_influences[t]
        rho = self.correlations[t, a, b]
        variance = rho**2 - self.kernels[t, a, b]
        delta = rng.standard_normal((size, len(influence))) @ influence
        pairs = (rho + delta) ** 2 - 2 * variance
        draws = np.broadcast_to(self.kernels[t], (size, *self.kernels[t].shape)).copy()
        draws[:, a, b] = draws[:, b, a] = pairs
        return draws


def _reject_keys(keys: pl.DataFrame, problem: str) -> None:
    if keys.height:
        raise ValueError(f"{keys.height} {problem}: {keys.head(5).rows()}")


def fit_first_stage(survey: Survey) -> FirstStage:
    """Fit Balanced Item and Pair Margins and the Joint Scale Sandwich."""
    years = (
        pl.concat([survey.respondents["year"].unique(), survey.items["year"].unique()])
        .unique()
        .sort()
    )
    items = survey.items["item"].unique().sort()
    fielded = survey.items.select("year", "item")
    missing = (
        years.to_frame()
        .join(items.to_frame(), how="cross", validate="m:m")
        .join(fielded, on=["year", "item"], how="anti", validate="m:m")
        .sort("year", "item")
    )
    _reject_keys(missing, "Missing Item-Year Keys")

    thresholds = fit_thresholds(survey)
    pairs = fit_correlations(pairwise_margins(survey), thresholds, influences=True)
    keys = ["year", "item_a", "item_b"]
    _reject_keys(pairs.filter(n=0).select(keys), "Pairs Without Joint Respondents")
    _reject_keys(
        pairs.filter(pl.col("rho").is_null()).select(keys), "Unidentified Correlations"
    )
    names = tuple(items)
    correlations = correlation_array(pairs, names, years.to_list())
    people = annual_clusters(cluster_membership(survey))
    influences = correlation_influences(survey, people, pairs, names, years.to_list())
    variance = np.stack([np.einsum("cp,cp->p", z, z) for z in influences])
    pairs = (
        pairs.sort(keys)
        .drop("influence", "width")
        .with_columns(variance=pl.Series(variance.ravel()))
    )
    kernels = correlations**2
    a, b = np.triu_indices(len(names), 1)
    kernels[:, a, b] -= variance
    kernels[:, b, a] = kernels[:, a, b]
    sampling = sampling_covariance(survey, thresholds, people)
    scales = sampling.index.join(
        thresholds.scales.select("year", "item", "s"),
        on=["year", "item"],
        validate="1:1",
        maintain_order="left",
    )
    observed = scales["s"].is_not_null().to_numpy()
    return FirstStage(
        years.to_numpy(),
        names,
        thresholds,
        pairs,
        correlations,
        kernels,
        influences,
        scales.filter(observed),
        sampling.covariance[np.ix_(observed, observed)],
    )

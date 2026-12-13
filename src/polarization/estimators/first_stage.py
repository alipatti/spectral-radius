from dataclasses import dataclass

import numpy as np
import polars as pl

from polarization.data.margins import pairwise_margins
from polarization.data.survey import Survey
from polarization.estimators.correlations import correlation_array, fit_correlations
from polarization.estimators.sampling import sampling_covariance
from polarization.estimators.thresholds import ThresholdFit, fit_thresholds


@dataclass(frozen=True)
class FirstStage:
    """Store Labeled Marginal Estimates and Their Walk Inputs."""

    years: np.ndarray
    items: tuple[str, ...]
    thresholds: ThresholdFit
    pairs: pl.DataFrame
    correlations: np.ndarray
    scales: pl.DataFrame
    """Index Both Covariance Axes by These Observed (Year, Item) Rows."""
    covariance: np.ndarray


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
    pairs = fit_correlations(pairwise_margins(survey), thresholds)
    keys = ["year", "item_a", "item_b"]
    _reject_keys(pairs.filter(n=0).select(keys), "Pairs Without Joint Respondents")
    _reject_keys(
        pairs.filter(pl.col("rho").is_null()).select(keys), "Unidentified Correlations"
    )
    names = tuple(items)
    correlations = correlation_array(pairs, names, years.to_list())
    sampling = sampling_covariance(survey, thresholds)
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
        scales.filter(observed),
        sampling.covariance[np.ix_(observed, observed)],
    )

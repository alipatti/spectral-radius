from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, fields
from time import perf_counter

import numpy as np
import polars as pl

from polarization.data.margins import pairwise_margins
from polarization.data.survey import Survey
from polarization.estimands import estimands
from polarization.estimators.correlations import correlation_array, fit_correlations
from polarization.estimators.sampling import SamplingCovariance, sampling_covariance
from polarization.estimators.thresholds import ThresholdFit, fit_thresholds
from polarization.estimators.walk import (
    HyperparameterPosterior,
    WalkModel,
    WalkPosterior,
    WalkPrior,
)


@contextmanager
def timed(seconds: dict[str, float], step: str) -> Generator[None]:
    start = perf_counter()
    yield
    seconds[step] = perf_counter() - start


class NullCorrelations(ValueError):
    """Carry First-Stage Diagnostics When a Pair Is Unidentified."""

    def __init__(
        self,
        pairs: pl.DataFrame,
        invariance: pl.DataFrame,
        seconds: dict[str, float],
        years: np.ndarray,
        correlations: np.ndarray,
    ) -> None:
        super().__init__(f"Null Correlations in {len(pairs)} Item-Year Pairs")
        self.pairs = pairs
        self.invariance = invariance
        self.seconds = seconds
        self.years = years
        self.correlations = correlations


@dataclass(frozen=True)
class TwoStageFit:
    """Store Both Stages in Year-Major, Alphabetical Item Order."""

    years: np.ndarray
    items: tuple[str, ...]
    thresholds: ThresholdFit
    correlations: np.ndarray
    sampling: SamplingCovariance
    min_eigenvalues: np.ndarray
    posterior: WalkPosterior
    seconds: dict[str, float]

    @property
    def hyperparameters(self) -> HyperparameterPosterior:
        return self.posterior.hyperparameters

    def summaries(self, rng: np.random.Generator, size: int = 4000) -> pl.DataFrame:
        """Summarize Posterior Draws of the Four Yearly Estimands."""
        if size < 2:
            raise ValueError("Supply at Least Two Draws")

        draws = estimands(self.posterior.draw(rng, size), self.correlations)
        frames = []

        for field in fields(draws):
            values = np.broadcast_to(
                getattr(draws, field.name), (size, len(self.years))
            )
            p05, p50, p95 = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
            # centering on the first draw preserves exact point masses
            centered = values - values[0]
            frames.append(
                pl.DataFrame(
                    {
                        "year": self.years,
                        "estimand": field.name,
                        "mean": values[0] + centered.mean(axis=0),
                        "sd": centered.std(axis=0, ddof=1),
                        "p05": p05,
                        "p50": p50,
                        "p95": p95,
                    }
                )
            )

        return pl.concat(frames).sort("year", "estimand")


def fit_two_stage(
    survey: Survey, rng: np.random.Generator | None = None, *, hyper_draws: int = 1024
) -> TwoStageFit:
    """Fit the Two-Stage Estimator to a Balanced Survey."""
    years = survey.items["year"].unique().sort().to_numpy()
    items = tuple(survey.items["item"].unique().sort())
    seconds = {}

    with timed(seconds, "thresholds"):
        thresholds = fit_thresholds(survey)

    with timed(seconds, "pairwise_margins"):
        margins = pairwise_margins(survey)

    with timed(seconds, "correlations"):
        pairs = fit_correlations(margins, thresholds)
        correlations = correlation_array(pairs, items, years.tolist())

    missing = pairs.filter(pl.col("rho").is_null())

    if len(missing):
        counts = margins.group_by("year", "item_a", "item_b").agg(pl.col("n").sum())
        missing = missing.join(
            counts,
            on=["year", "item_a", "item_b"],
            how="left",
            validate="1:1",
        ).with_columns(pl.col("n").fill_null(0))
        raise NullCorrelations(
            missing, thresholds.invariance, seconds, years, correlations
        )

    with timed(seconds, "sampling_covariance"):
        sampling = sampling_covariance(survey, thresholds)

    with timed(seconds, "walk_kernel"):
        prior = WalkPrior(years, correlations)
        scales = sampling.index.join(
            thresholds.scales,
            on=["year", "item"],
            how="left",
            validate="1:1",
            maintain_order="left",
        )
        observed = scales["s"].is_not_null().to_numpy()
        scales = scales.filter(observed)
        model = WalkModel(
            prior,
            scales["s"].to_numpy(),
            np.searchsorted(years, scales["year"]),
            np.searchsorted(items, scales["item"]),
            sampling.covariance[np.ix_(observed, observed)],
        )

    with timed(seconds, "hyperparameter_posterior"):
        posterior = model.posterior(
            np.random.default_rng(1988) if rng is None else rng, hyper_draws
        )

    return TwoStageFit(
        years,
        items,
        thresholds,
        correlations,
        sampling,
        prior.min_eigenvalues,
        posterior,
        seconds,
    )

from dataclasses import dataclass, fields

import numpy as np
import polars as pl

from polarization.data.survey import Survey
from polarization.estimands import estimands
from polarization.estimators.first_stage import FirstStage, fit_first_stage
from polarization.estimators.walk import (
    HyperparameterPosterior,
    WalkModel,
    WalkPosterior,
    WalkPrior,
)


@dataclass(frozen=True)
class TwoStageFit:
    """Store Both Stages in Year-Major, Alphabetical Item Order."""

    first_stage: FirstStage
    posterior: WalkPosterior

    @property
    def hyperparameters(self) -> HyperparameterPosterior:
        return self.posterior.hyperparameters

    @property
    def min_eigenvalues(self) -> np.ndarray:
        return self.posterior.model.prior.min_eigenvalues

    def summaries(
        self,
        rng: np.random.Generator,
        size: int = 4000,
        *,
        components: int | None = None,
    ) -> pl.DataFrame:
        """Summarize Yearly Estimands Over Posterior Paths and Mixture Components."""
        paths = self.posterior.draw(rng, size, components=components)
        draws = estimands(paths, self.first_stage.correlations)
        frames = []

        for field in fields(draws):
            values = np.broadcast_to(getattr(draws, field.name), paths.shape[:2])
            p05, p50, p95 = np.quantile(values, [0.05, 0.5, 0.95], axis=0)
            frames.append(
                pl.DataFrame(
                    {
                        "year": self.first_stage.years,
                        "estimand": field.name,
                        "p05": p05,
                        "p50": p50,
                        "p95": p95,
                    }
                )
            )

        return pl.concat(frames).sort("year", "estimand")


def fit_walk(
    first_stage: FirstStage,
    rng: np.random.Generator,
    *,
    hyper_draws: int = 4096,
) -> TwoStageFit:
    """Condition the Scale Walk on a Fitted First Stage."""
    scales = first_stage.scales
    prior = WalkPrior(first_stage.years, first_stage.correlations)
    model = WalkModel(
        prior,
        scales["s"].to_numpy(),
        np.searchsorted(first_stage.years, scales["year"]),
        np.searchsorted(first_stage.items, scales["item"]),
        first_stage.covariance,
    )
    return TwoStageFit(first_stage, model.posterior(rng, hyper_draws))


def fit_two_stage(
    survey: Survey,
    rng: np.random.Generator | None = None,
    *,
    hyper_draws: int = 4096,
) -> TwoStageFit:
    """Fit the Two-Stage Estimator to a Balanced Survey."""
    return fit_walk(
        fit_first_stage(survey),
        np.random.default_rng(1988) if rng is None else rng,
        hyper_draws=hyper_draws,
    )

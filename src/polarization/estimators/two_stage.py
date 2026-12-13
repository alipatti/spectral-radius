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

    @property
    def projection_distances(self) -> np.ndarray:
        return self.posterior.model.prior.projection_distances

    def summaries(
        self,
        rng: np.random.Generator,
        size: int = 4000,
        *,
        components: int | None = None,
    ) -> pl.DataFrame:
        """Summarize Yearly Estimands Over Posterior Paths and Mixture Components."""
        paths = self.posterior.draw(rng, size, components=components)
        stage = self.first_stage
        rows = []

        for t, year in enumerate(stage.years):
            samples: dict[str, list[np.ndarray]] = {}

            for start in range(0, size, 128):
                chunk = paths[start : start + 128, t]
                kernels = stage.draw_kernels(t, rng, len(chunk))
                draws = estimands(chunk, kernels)

                for field in fields(draws):
                    samples.setdefault(field.name, []).append(
                        getattr(draws, field.name)
                    )

            for name, chunks in samples.items():
                p05, p50, p95 = np.quantile(np.concatenate(chunks), [0.05, 0.5, 0.95])
                rows.append((year, name, p05, p50, p95))

        return pl.DataFrame(
            rows, schema=["year", "estimand", "p05", "p50", "p95"], orient="row"
        ).sort("year", "estimand")


def fit_walk(
    first_stage: FirstStage,
    rng: np.random.Generator,
    *,
    hyper_draws: int = 4096,
) -> TwoStageFit:
    """Condition the Scale Walk on a Fitted First Stage."""
    scales = first_stage.scales
    prior = WalkPrior(first_stage.years, first_stage.kernels)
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

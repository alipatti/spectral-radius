from dataclasses import fields

import numpy as np
import polars as pl

from polarization.estimands import Estimands, estimands
from polarization.estimators.two_stage import TwoStageFit
from polarization.estimators.walk import HyperparameterPosterior


def yearly_quantiles(year: int, batches: list[Estimands]) -> pl.DataFrame:
    """Summarize Matched Estimand Draws Across All Batches of a Year."""
    rows = []
    for field in fields(Estimands):
        samples = np.concatenate([getattr(batch, field.name) for batch in batches])
        rows.append((year, field.name, *np.quantile(samples, [0.05, 0.5, 0.95])))
    return pl.DataFrame(
        rows, schema=["year", "estimand", "p05", "p50", "p95"], orient="row"
    ).sort("estimand")


def estimand_quantiles(
    fit: TwoStageFit,
    rng: np.random.Generator,
    size: int = 4000,
    *,
    components: int | None = None,
) -> pl.DataFrame:
    """Summarize Yearly Functionals Over Joint Kernel and Scale Draws."""
    paths = fit.posterior.draw(rng, size, components=components)
    results = []
    for t, (year, kernel) in enumerate(
        zip(fit.first_stage.years, fit.first_stage.kernels, strict=True)
    ):
        batches = []
        for start in range(0, size, 128):
            chunk = paths[start : start + 128, t]
            batches.append(estimands(chunk, kernel.draw(rng, len(chunk))))
        results.append(yearly_quantiles(year, batches))
    return pl.concat(results)


def kernel_diagnostics(fit: TwoStageFit) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "year": fit.first_stage.years,
            "minimum_eigenvalue": fit.min_eigenvalues,
            "projection_distance": fit.projection_distances,
        }
    )


def hyperparameter_summary(posterior: HyperparameterPosterior) -> pl.DataFrame:
    """Summarize the Weighted Posterior on the Original Scales."""
    rows = []
    positive = posterior.weights > 0
    weights = posterior.weights[positive]

    for name, logs in zip(("omega", "psi"), posterior.draws[positive].T, strict=True):
        values = np.exp(logs)
        mean = weights @ values
        sd = np.sqrt(weights @ ((values - mean) ** 2))
        quantiles = np.quantile(
            values, [0.05, 0.5, 0.95], weights=weights, method="inverted_cdf"
        )
        rows.append((name, mean, sd, *quantiles))

    return pl.DataFrame(
        rows, schema=["parameter", "mean", "sd", "p05", "p50", "p95"], orient="row"
    ).with_columns(ess=pl.lit(posterior.ess))

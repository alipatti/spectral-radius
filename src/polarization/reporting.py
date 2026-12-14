from dataclasses import fields

import numpy as np
import polars as pl

from polarization.estimands import Estimands, estimands
from polarization.estimators.thresholds import ItemFit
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
) -> pl.DataFrame:
    """Summarize Yearly Functionals Over Joint Kernel and Scale Draws."""
    paths = fit.posterior.draw(rng, size)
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


_ITEM_KEY = {"year": pl.Int64, "item": pl.String}


def cut_table(fits: dict[str, ItemFit]) -> pl.DataFrame:
    """Label Standardized Item Cuts."""
    rows = [
        (year, item, k, a)
        for item, fit in fits.items()
        for year, cuts in zip(fit.years, fit.a, strict=True)
        for k, a in enumerate(cuts, 1)
    ]
    schema = {**_ITEM_KEY, "cut": pl.Int64, "a": pl.Float64}
    return (
        pl.DataFrame(rows, schema=schema, orient="row")
        .fill_nan(None)
        .sort("year", "item", "cut")
    )


def scale_table(fits: dict[str, ItemFit]) -> pl.DataFrame:
    """Label Base-Anchored Locations and Log Scales of Ordered Items."""
    rows = [
        (year, item, mu, s)
        for item, fit in fits.items()
        if fit.a.shape[1] > 1
        for year, (mu, s) in zip(fit.years, fit.anchored_parameters(), strict=True)
    ]
    schema = {**_ITEM_KEY, "mu": pl.Float64, "s": pl.Float64}
    return (
        pl.DataFrame(rows, schema=schema, orient="row")
        .fill_nan(None)
        .sort("year", "item")
    )


def invariance_table(fits: dict[str, ItemFit]) -> pl.DataFrame:
    """Label Invariance Deviances and Degrees of Freedom."""
    rows = [
        (item, fit.deviance, fit.df) for item, fit in fits.items() if fit.a.shape[1] > 2
    ]
    return pl.DataFrame(
        rows,
        schema={"item": pl.String, "deviance": pl.Float64, "df": pl.Int64},
        orient="row",
    )

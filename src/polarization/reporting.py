from dataclasses import fields

import numpy as np
import polars as pl

from polarization.estimands import Estimands, estimands, squared_norm
from polarization.estimators.thresholds import ItemFit
from polarization.estimators.two_stage import TwoStageFit
from polarization.estimators.walk import HyperparameterPosterior


def yearly_quantiles(
    year: int,
    batches: list[Estimands],
    identifying_norms: list[np.ndarray] | None = None,
) -> pl.DataFrame:
    """Summarize Matched Estimand Draws Across All Batches of a Year."""
    draws = {
        field.name: [getattr(batch, field.name) for batch in batches]
        for field in fields(Estimands)
    }

    if identifying_norms is not None:
        draws["identifying_squared_norm"] = identifying_norms

    rows = [
        (year, name, *np.quantile(np.concatenate(parts), [0.05, 0.5, 0.95]))
        for name, parts in draws.items()
    ]
    return pl.DataFrame(
        rows, schema=["year", "estimand", "p05", "p50", "p95"], orient="row"
    ).sort("estimand")


def estimand_quantiles(
    fit: TwoStageFit,
    rng: np.random.Generator,
    size: int = 4000,
) -> pl.DataFrame:
    """Report Quantiles and the Binary Scale Variance Share of the Full Squared Norm.

    The share is one minus the ratio of empirical variances with binary log
    scales fixed at their yearly posterior medians versus varying. Both use
    the same draws of kernels and identifying scales. A constant full norm
    has undefined share. This finite-draw sensitivity can be negative, and
    the population variance need not exist under flat dispersion priors.
    """
    paths = fit.posterior.draw(rng, size)
    stage = fit.first_stage
    identifying = np.array([stage.thresholds[j].a.shape[1] >= 2 for j in stage.items])
    results = []
    for t, (year, kernel) in enumerate(zip(stage.years, stage.kernels, strict=True)):
        batches = []
        subnorms = []
        fixed_norms = []
        median_scales = np.exp(np.median(paths[:, t], axis=0))

        for start in range(0, size, 128):
            chunk = paths[start : start + 128, t]
            kernels = kernel.draw(rng, len(chunk))
            batches.append(estimands(chunk, kernels))
            variances = np.exp(chunk)
            subnorms.append(squared_norm(np.where(identifying, variances, 0), kernels))
            fixed_norms.append(
                squared_norm(np.where(identifying, variances, median_scales), kernels)
            )

        full = np.concatenate([batch.squared_norm for batch in batches])
        share = (
            1 - np.var(np.concatenate(fixed_norms)) / np.var(full)
            if np.ptp(full)
            else None
        )
        results.append(
            yearly_quantiles(year, batches, subnorms).with_columns(
                binary_scale_variance_share=pl.when(
                    pl.col("estimand") == "squared_norm"
                ).then(pl.lit(share, pl.Float64))
            )
        )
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

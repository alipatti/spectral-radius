from dataclasses import fields
from functools import partial

import numpy as np
import polars as pl

from polarization.estimands import Estimands
from polarization.estimators.correction import corrected, corrected_draws
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.groups import GroupFit, GroupFits
from polarization.estimators.sampling import KernelFit
from polarization.estimators.thresholds import ItemFit
from polarization.estimators.two_stage import TwoStageFit
from polarization.estimators.walk import HyperparameterPosterior

# changes since the base year are differences for these and log ratios otherwise
ADDITIVE = frozenset(
    {
        "concentration",
        "mean_log_variance",
        "between_share",
        "within_share",
        "cross_share",
        "trace_share",
        "alignment",
    }
)

_FIXED_BINARY = "fixed_binary_squared_norm"
_REPORTED = (*(field.name for field in fields(Estimands)), "identifying_squared_norm")
# every functional drawn per year, identified or not
_DRAWN = (*_REPORTED, _FIXED_BINARY, "mean_log_variance")

type Upper = tuple[np.ndarray, np.ndarray]


def _contract(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Dot the Last Axes, Broadcasting the Rest Without Materializing Products."""
    return (left[..., None, :] @ right[..., :, None])[..., 0, 0]


def _quadratic(
    variances: np.ndarray,
    diagonal: np.ndarray,
    pairs: np.ndarray,
    upper: Upper,
) -> np.ndarray:
    """Sum a Symmetric Matrix's Entries, Each Scaled by Both Items' Variances.

    The matrix is given by its diagonal and its upper-triangle pairs.
    """
    products = variances[..., upper[0]] * variances[..., upper[1]]
    return _contract(variances**2, diagonal) + 2 * _contract(products, pairs)


def _concentration(squared: np.ndarray, q: int) -> np.ndarray:
    return (q + 2 * squared.sum(axis=-1)) / q**2


def kernel_statistics(
    log_scales: np.ndarray,
    pairs: np.ndarray,
    *,
    upper: Upper,
    identifying: np.ndarray,
    median_scales: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute Plug-In Functionals of Log Scales and Signed Pair Correlations."""
    variances = np.exp(log_scales)
    squared = pairs**2
    q = log_scales.shape[-1]

    def norm(variances: np.ndarray) -> np.ndarray:
        return _quadratic(variances, np.ones(q), squared, upper)

    return {
        "squared_norm": norm(variances),
        "trace": variances.sum(axis=-1),
        "concentration": _concentration(squared, q),
        "identifying_squared_norm": norm(np.where(identifying, variances, 0)),
        _FIXED_BINARY: norm(np.where(identifying, variances, median_scales)),
        "mean_log_variance": log_scales.mean(axis=-1),
    }


def _year_draws(
    log_scales: np.ndarray,
    kernel: KernelFit,
    stage: FirstStage,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Draw Every Covariance Functional in One Year, Corrected for Bias.

    Reinforcement is the residual factor of the corrected norm, trace, and
    concentration, so the decomposition of the norm stays exact.
    """
    statistic = partial(
        kernel_statistics,
        upper=(kernel.left, kernel.right),
        identifying=np.isin(np.arange(kernel.n_items), stage.scales.item_index),
        median_scales=np.exp(np.median(log_scales, axis=0)),
    )
    draws = corrected_draws(
        statistic,
        log_scales,
        (kernel.estimate,),
        rng,
        stage.correction,
        stage.coefficients,
    )
    reinforcement = draws["squared_norm"] / (
        draws["trace"] ** 2 * draws["concentration"]
    )
    return draws | {"reinforcement": reinforcement}


def estimand_draws(
    fit: TwoStageFit,
    rng: np.random.Generator,
    size: int = 4000,
) -> pl.DataFrame:
    """Draw Every Functional by Year in Long Form.

    Scale paths and kernels are drawn jointly, so draws with the same index
    match across functionals and years. Items without scale observations, such
    as binary or freed items, count as non-identifying. Each draw is the
    functional at the draw's scales, corrected for bias, plus centered
    multiplier noise from the cluster scores.
    """
    stage = fit.first_stage

    paths = fit.posterior.draw(rng, size) if fit.posterior else None
    frames = [
        pl.DataFrame(
            {
                "year": year,
                "estimand": name,
                "draw": np.arange(size),
                "value": value,
            },
            schema_overrides={"year": pl.Int64, "value": pl.Float64},
        )
        for t, (year, kernel) in enumerate(
            zip(stage.years.tolist(), stage.kernels, strict=True)
        )
        for name, value in (
            _year_draws(paths[:, t], kernel, stage, rng)
            if paths is not None
            else _unscaled_draws(kernel, stage, rng, size)
        ).items()
    ]
    return pl.concat(frames)


def _unscaled_draws(
    kernel: KernelFit,
    stage: FirstStage,
    rng: np.random.Generator,
    size: int,
) -> dict[str, np.ndarray | None]:
    """Retain Only the Functional Identified by the Correlation Matrix."""
    # repeat one scalar instead of perturbing every pair for every draw
    if len(kernel.influences) == 0:
        concentration = _concentration(kernel.rho**2, kernel.n_items)
        return dict.fromkeys(_DRAWN) | {"concentration": np.full(size, concentration)}

    draws = corrected_draws(
        lambda _, pairs: {"concentration": _concentration(pairs**2, kernel.n_items)},
        np.empty((size, 0)),
        (kernel.estimate,),
        rng,
        stage.correction,
        stage.coefficients,
    )
    return dict.fromkeys(_DRAWN) | draws


def variance_draws(
    fit: TwoStageFit,
    rng: np.random.Generator,
    size: int = 1000,
) -> pl.DataFrame:
    """Draw Each Item's Log Variance by Year in Long Form."""
    stage = fit.first_stage
    keys = pl.DataFrame(
        [
            (year, item)
            for year, kernel in zip(stage.years, stage.kernels, strict=True)
            for item in kernel.items
        ],
        schema=_ITEM_KEY,
        orient="row",
    )
    # a single null per item-year suffices for every unidentified quantile
    values = (
        fit.posterior.draw(rng, size)
        if fit.posterior
        else np.full((1, keys.height), np.nan)
    )
    return pl.concat([keys] * len(values)).with_columns(
        pl.Series("draw", np.repeat(np.arange(len(values)), keys.height)),
        pl.Series("value", values.ravel(), nan_to_null=True),
    )


def correlation_table(stage: FirstStage) -> pl.DataFrame:
    """List Each Year's Signed Pair Correlations Under Item Names."""
    return pl.concat(
        pl.DataFrame(
            {
                "year": year,
                "item_a": pl.Series(kernel.items).gather(kernel.left),
                "item_b": pl.Series(kernel.items).gather(kernel.right),
                "rho": kernel.rho,
            },
            schema_overrides={"year": pl.Int64},
        )
        for year, kernel in zip(stage.years.tolist(), stage.kernels, strict=True)
    )


def group_statistics(
    log_scales: np.ndarray,
    pairs: np.ndarray,
    shares: np.ndarray,
    means: np.ndarray,
    *,
    upper: Upper,
    included: np.ndarray,
) -> dict[str, np.ndarray]:
    """Split the Plug-In Squared Norm Into Within, Between, and Cross Terms.

    With W = Sigma - B, the squared norm is ||W||^2 + ||B||^2 + 2 tr(WB).
    """
    variances = np.exp(log_scales)
    weights = np.where(included, shares, 0)[..., None]
    diagonal = (weights * means**2).sum(axis=-2)
    between = (weights * means[..., upper[0]] * means[..., upper[1]]).sum(axis=-2)
    norm = _quadratic(variances, np.ones(log_scales.shape[-1]), pairs**2, upper)
    shared = _quadratic(variances, diagonal, pairs * between, upper)
    squared_between = _quadratic(variances, diagonal**2, between**2, upper)
    cross = shared - squared_between
    within = norm - 2 * shared + squared_between
    return {
        "within_term": within,
        "between_term": squared_between,
        "cross_term": 2 * cross,
        "between_share": squared_between / norm,
        "within_share": within / norm,
        "cross_share": 2 * cross / norm,
        "trace_share": _contract(variances, diagonal) / variances.sum(axis=-1),
        "alignment": cross / np.sqrt(within * squared_between),
    }


def group_draws(
    fit: TwoStageFit,
    groups: GroupFits,
    rng: np.random.Generator,
    size: int = 4000,
) -> pl.DataFrame:
    """Draw the Between-Within Split of the Squared Norm for Each Cut.

    Supply a fit with an identified scale posterior.
    The correlations, group shares, and group means come from the same
    respondents, so one multiplier vector per draw perturbs all three.
    """
    assert fit.posterior is not None
    paths = fit.posterior.draw(rng, size)
    stage = fit.first_stage
    frames = [
        pl.DataFrame(
            {
                "grouping": grouping,
                "year": group.year,
                "estimand": name,
                "draw": np.arange(size),
                "value": value,
            },
            schema_overrides={"year": pl.Int64, "value": pl.Float64},
        )
        for grouping, fits in groups.items()
        for t, (kernel, group) in enumerate(zip(stage.kernels, fits, strict=True))
        for name, value in corrected_draws(
            partial(
                group_statistics,
                upper=(kernel.left, kernel.right),
                included=group.included,
            ),
            paths[:, t],
            (kernel.estimate, *group.estimates),
            rng,
            stage.correction,
            stage.coefficients,
        ).items()
    ]
    empty = pl.DataFrame(
        schema={
            "grouping": pl.String,
            "year": pl.Int64,
            "estimand": pl.String,
            "draw": pl.Int64,
            "value": pl.Float64,
        }
    )
    return pl.concat([empty, *frames])


def between_table(
    stage: FirstStage,
    groups: GroupFits,
    rng: np.random.Generator,
) -> pl.DataFrame:
    """List Each Year's Bias-Corrected Between Covariance in Standardized Units.

    Every entry is quadratic in the means, so noise in the means inflates the
    plug-in as it does a squared correlation, and the stage's correction
    removes it. Each pair appears once, with its items in the stage's order.
    """
    if not groups:
        return pl.DataFrame(
            schema={
                "grouping": pl.String,
                "year": pl.Int64,
                "item_a": pl.String,
                "item_b": pl.String,
                "between": pl.Float64,
            }
        )

    def table(grouping: str, fit: GroupFit, kernel: KernelFit) -> pl.DataFrame:
        items = np.array(kernel.items)
        upper = np.triu_indices(kernel.n_items)
        between = corrected(
            lambda shares, means: {"between": fit.between(shares, means)},
            fit.estimates,
            rng,
            stage.correction,
            stage.coefficients,
        )["between"]
        return pl.DataFrame(
            {
                "grouping": grouping,
                "year": fit.year,
                "item_a": items[upper[0]],
                "item_b": items[upper[1]],
                "between": between[upper],
            },
            schema_overrides={"year": pl.Int64},
        )

    return pl.concat(
        table(grouping, fit, kernel)
        for grouping, fits in groups.items()
        for fit, kernel in zip(fits, stage.kernels, strict=True)
    )


def group_means_table(
    stage: FirstStage,
    groups: GroupFits,
) -> pl.DataFrame:
    """List Every Group's Standardized Mean by Item, Small Groups Included."""
    return pl.DataFrame(
        [
            (
                grouping,
                fit.year,
                group,
                float(fit.shares[g]),
                int(fit.respondents[g]),
                bool(fit.included[g]),
                item,
                float(fit.means[g, j]),
                float(np.sqrt(fit.covariance[g, j, g, j])),
            )
            for grouping, fits in groups.items()
            for fit, kernel in zip(fits, stage.kernels, strict=True)
            for g, group in enumerate(fit.groups)
            for j, item in enumerate(kernel.items)
        ],
        schema={
            "grouping": pl.String,
            "year": pl.Int64,
            "group": pl.String,
            "share": pl.Float64,
            "respondents": pl.Int64,
            "included": pl.Boolean,
            "item": pl.String,
            "mean": pl.Float64,
            "se": pl.Float64,
        },
        orient="row",
    )


def _keys(frame: pl.DataFrame, *dropped: str) -> list[str]:
    return [name for name in frame.columns if name not in {*dropped, "value"}]


def changes(draws: pl.DataFrame) -> pl.DataFrame:
    """Express Each Draw Relative to Its First Year."""
    value = pl.col("value")
    base = value.sort_by("year").first().over(_keys(draws, "year"))
    additive = pl.col("estimand").is_in(list(ADDITIVE))
    return draws.with_columns(
        pl.when(additive).then(value - base).otherwise((value / base).log())
    )


# log of the squared norm = 2 log trace + log concentration + log reinforcement
DECOMPOSITION = {
    "squared_norm": 1.0,
    "trace": 2.0,
    "concentration": 1.0,
    "reinforcement": 1.0,
}


def decomposition(draws: pl.DataFrame) -> pl.DataFrame:
    """Split Each Draw's Log Growth in the Squared Norm Into Exact Factors."""
    weight = pl.col("estimand").replace_strict(DECOMPOSITION, return_dtype=pl.Float64)
    value = pl.col("value").log() * weight
    base = value.sort_by("year").first().over(_keys(draws, "year"))
    return draws.filter(pl.col("estimand").is_in(list(DECOMPOSITION))).with_columns(
        value - base
    )


# the squared norm is the sum of these, and the correction keeps that exact,
# since every term is corrected with the same multipliers
GROUP_TERMS = ("within_term", "between_term", "cross_term")


def _log_mean(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    return pl.when(a != b).then((a - b) / (a.log() - b.log())).otherwise(a)


def group_decomposition(draws: pl.DataFrame) -> pl.DataFrame:
    """Credit Each Draw's Log Growth in the Squared Norm to Its Additive Terms.

    A term's credit is its change since the base year over the logarithmic mean
    of the base and current norms, the log-mean Divisia index, so the credits
    add up to the norm's log change and stay finite when it barely moves.
    """
    estimand, value, year = pl.col("estimand"), pl.col("value"), pl.col("year")
    terms = draws.filter(estimand.is_in(GROUP_TERMS))
    by_draw = _keys(terms, "estimand", "year")
    first = year == year.min()
    norm = pl.col("norm")
    base_norm = norm.filter(first).first().over(by_draw)
    base = value.filter(first).first().over(*by_draw, "estimand")
    return (
        terms.with_columns(norm=value.sum().over(*by_draw, "year"))
        .with_columns((value - base) / _log_mean(norm, base_norm))
        .drop("norm")
    )


def yearly_summary(draws: pl.DataFrame) -> pl.DataFrame:
    """Summarize Draws by Their 5th, 50th, and 95th Percentiles."""
    value = pl.col("value")
    return (
        draws.group_by(_keys(draws, "draw"), maintain_order=True)
        .agg(
            p05=value.quantile(0.05, "linear"),
            p50=value.quantile(0.5, "linear"),
            p95=value.quantile(0.95, "linear"),
        )
        .sort(_keys(draws, "draw"))
    )


def endpoint_growth(draws: pl.DataFrame) -> pl.DataFrame:
    """Summarize Each Draw's Decomposed Log Growth From the First Year to the Last."""
    growth = decomposition(draws)
    year = pl.col("year")
    return yearly_summary(growth.filter(year == year.max())).drop("year")


def growth_summary(draws: pl.DataFrame) -> pl.DataFrame:
    """Summarize Changes From the First to the Last Year."""
    year = pl.col("year")
    return yearly_summary(
        changes(draws).filter(year == year.max().over(_keys(draws, "year", "draw")))
    )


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
    draws = estimand_draws(fit, rng, size)
    wide = draws.pivot("estimand", index=["year", "draw"], values="value")
    full = pl.col("squared_norm")
    shares = wide.group_by("year").agg(
        share=pl.when(full.max() > full.min()).then(
            1 - pl.col(_FIXED_BINARY).var() / full.var()
        )
    )
    return (
        yearly_summary(draws.filter(pl.col("estimand").is_in(_REPORTED)))
        .join(shares, on="year", how="left", validate="m:1")
        .with_columns(
            binary_scale_variance_share=pl.when(
                pl.col("estimand") == "squared_norm"
            ).then("share")
        )
        .drop("share")
        .sort("year", "estimand")
    )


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
    """Label Base-Anchored Locations and Log Scales, Null for Unidentified Items."""
    rows = [
        (year, item, mu, s)
        for item, fit in fits.items()
        for year, (mu, s) in zip(fit.years, fit.anchored_parameters(), strict=True)
    ]
    schema = {**_ITEM_KEY, "mu": pl.Float64, "s": pl.Float64}
    return (
        pl.DataFrame(rows, schema=schema, orient="row")
        .fill_nan(None)
        .sort("year", "item")
    )

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import xlogy

from polarization.data.margins import univariate_margins
from polarization.data.survey import Survey
from polarization.estimators.measurement import (
    MIN_CUTS,
    MIN_YEARS,
    configure_cache,
    inverse_margin,
    item_objective,
    item_system,
    margin_parameters,
    standardized_cuts,
    unpack,
)


@dataclass(frozen=True)
class ThresholdFit:
    """Store Fitted Cuts, Margins, and Diagnostics."""

    standardized: pl.DataFrame
    scales: pl.DataFrame
    invariance: pl.DataFrame


def _regular_fit(
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    cuts = counts.shape[1] - 1

    if cuts == 2 or len(counts) == 1:
        return *margin_parameters(counts), 0.0

    initial, mu, s = margin_parameters(counts + 0.5)
    tau = initial[0]
    years = len(counts)
    extra = max(0, MIN_CUTS - cuts)
    padding = max(0, MIN_YEARS - years)

    def pack(tau: np.ndarray, mu: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.r_[
            tau[0],
            np.log(np.diff(tau)),
            np.zeros(extra),
            np.column_stack((mu[1:], s[1:])).ravel(),
            np.zeros(2 * padding),
        ]

    args = (np.pad(counts / counts.sum(), ((0, padding), (0, extra))), cuts)
    result = minimize(
        item_objective,
        pack(tau, mu, s),
        args=args,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 3000, "maxls": 50},
    )

    tau, mu, s = map(np.asarray, unpack(result.x, cuts + extra))
    tau, mu, s = tau[:cuts], mu[:years].copy(), s[:years].copy()
    cells, information, _ = item_system(tau, mu, s, counts)
    step = np.linalg.solve(information, np.einsum("tc,tcp->p", counts, cells))
    tau = tau + step[:cuts]
    mu[1:] += step[cuts::2]
    s[1:] += step[cuts + 1 :: 2]
    value, score = item_objective(pack(tau, mu, s), *args)

    if not np.max(np.abs(score)) < 1e-9:
        raise RuntimeError(f"Invariance Score Did Not Converge: {result.message}")

    sat = xlogy(counts, counts / counts.sum(axis=1, keepdims=True)).sum()
    deviance = max(0.0, 2 * (sat + float(value) * counts.sum()))
    return np.asarray(standardized_cuts(tau, mu[:, None], s[:, None])), mu, s, deviance


def _fit_item(
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    active = counts.sum(axis=0) > 0
    reduced = counts[:, active]
    observed = reduced > 0
    # singletons, adjacent pairs, and the two extremes have saturated boundary fits
    n = observed.sum(axis=1)
    regular = n > 2

    if reduced.shape[1] > 2:
        adjacent = (observed[:, :-1] & observed[:, 1:]).any(axis=1)
        regular |= (n == 2) & ~adjacent & ~(observed[:, 0] & observed[:, -1])

    if regular.all() and active.all():
        return (*_regular_fit(counts), (len(counts) - 1) * (counts.shape[1] - 3))

    a = inverse_margin(counts)
    mu = np.full(len(a), np.nan)
    s = mu.copy()
    deviance, df = 0.0, 0

    if regular.any():
        fitted, location, log_scale, deviance, df = _fit_item(reduced[regular])
        extended = np.pad(fitted, ((0, 0), (1, 1)), constant_values=(-np.inf, np.inf))
        a[regular] = extended[:, active.cumsum()[:-1]]

        if regular[0]:
            mu[regular], s[regular] = location, log_scale

    mu[0] = s[0] = 0.0
    return a, mu, s, deviance, df


def fit_thresholds(survey: Survey) -> ThresholdFit:
    """Fit Invariant Margins Using Available Responses in Each Fielded Year."""
    configure_cache()
    margins = univariate_margins(survey)
    cells = (
        survey.items.select("year", "item", "n_categories")
        .join(
            margins,
            on=["year", "item"],
            how="left",
            validate="1:m",
        )
        .sort("item", "year", "response")
    )
    cuts, scales, diagnostics = [], [], []

    for (item,), group in cells.partition_by("item", as_dict=True).items():
        years = group["year"].unique().sort().to_numpy()
        categories = group["n_categories"][0]
        counts = np.zeros((len(years), categories))
        observed = group.drop_nulls("response")
        counts[
            np.searchsorted(years, observed["year"]),
            observed["response"].to_numpy() - 1,
        ] = observed["weight"]
        a, mu, s, deviance, df = _fit_item(counts)
        cuts.extend(
            (int(year), item, k, x)
            for year, row in zip(years, a, strict=True)
            for k, x in enumerate(row, 1)
        )

        if categories > 2:
            scales.extend(
                (int(year), item, m, v) for year, m, v in zip(years, mu, s, strict=True)
            )

        if categories > 3:
            diagnostics.append((item, deviance, df))

    key = {"year": pl.Int64, "item": pl.String}
    table = (
        pl.DataFrame(
            cuts,
            schema={
                **key,
                "cut": pl.Int64,
                "a": pl.Float64,
            },
            orient="row",
        )
        .fill_nan(None)
        .sort("year", "item", "cut")
    )
    return ThresholdFit(
        table,
        pl.DataFrame(
            scales, schema={**key, "mu": pl.Float64, "s": pl.Float64}, orient="row"
        )
        .fill_nan(None)
        .sort("year", "item"),
        pl.DataFrame(
            diagnostics,
            schema={"item": pl.String, "deviance": pl.Float64, "df": pl.Int64},
            orient="row",
        ),
    )

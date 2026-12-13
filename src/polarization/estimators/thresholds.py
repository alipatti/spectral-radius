from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri, xlogy

from polarization.data.margins import univariate_margins
from polarization.data.survey import Survey


@dataclass(frozen=True)
class ThresholdFit:
    """Store Fitted and Unrestricted Cuts, Base Cuts, Margins, and Diagnostics."""

    standardized: pl.DataFrame
    unrestricted: pl.DataFrame
    tau: pl.DataFrame
    scales: pl.DataFrame
    invariance: pl.DataFrame


def _probabilities(a: np.ndarray) -> np.ndarray:
    # subtract survival probabilities in the upper tail
    middle = np.where(
        a[:, :-1] > 0,
        ndtr(-a[:, :-1]) - ndtr(-a[:, 1:]),
        np.diff(ndtr(a), axis=1),
    )
    return np.column_stack((ndtr(a[:, 0]), middle, ndtr(-a[:, -1])))


def _unpack(theta: np.ndarray, cuts: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tau = theta[0] + np.r_[0, np.exp(theta[1:cuts]).cumsum()]
    mu, s = theta[cuts:].reshape(-1, 2).T
    return tau, np.r_[0, mu], np.r_[0, s]


def _objective(theta: np.ndarray, counts: np.ndarray) -> tuple[float, np.ndarray]:
    cuts = counts.shape[1] - 1
    tau, mu, s = _unpack(theta, cuts)
    precision = np.exp(-s[:, None] / 2)
    a = (tau - mu[:, None]) * precision
    p = _probabilities(a).clip(min=1e-300)
    density = np.exp(-0.5 * a**2) / np.sqrt(2 * np.pi)
    da = np.diff(counts / p, axis=1) * density
    dtau = (da * precision).sum(axis=0)[::-1].cumsum()[::-1]
    dtau[1:] *= np.diff(tau)
    dmu = -(da * precision).sum(axis=1)
    ds = -0.5 * (da * a).sum(axis=1)
    return -float((counts * np.log(p)).sum()), np.r_[
        dtau, np.column_stack((dmu[1:], ds[1:])).ravel()
    ]


def _empirical(counts: np.ndarray) -> np.ndarray:
    totals = counts.sum(axis=1, keepdims=True)
    cumulative = counts.cumsum(axis=1)[:, :-1]
    # use the smaller tail to retain exact infinities for empty end categories
    upper = counts[:, ::-1].cumsum(axis=1)[:, -2::-1]
    with np.errstate(invalid="ignore"):
        return np.where(
            cumulative < upper, ndtri(cumulative / totals), -ndtri(upper / totals)
        )


def _regular_fit(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    empirical = _empirical(counts)
    cuts = empirical.shape[1]

    if cuts == 2:
        sigma = np.diff(empirical[0]) / np.diff(empirical, axis=1).ravel()
        return empirical, empirical[0, 0] - sigma * empirical[:, 0], 2 * np.log(sigma)

    initial = _empirical(counts + 0.5)
    tau = initial[0]
    sigma = np.ptp(tau) / np.ptp(initial, axis=1)
    mu = tau.mean() - sigma * initial.mean(axis=1)
    start = np.r_[
        tau[0],
        np.log(np.diff(tau)),
        np.column_stack((mu[1:], 2 * np.log(sigma[1:]))).ravel(),
    ]
    result = minimize(
        _objective,
        start,
        args=(counts / counts.sum(),),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 3000, "maxls": 50},
    )

    if not result.success:
        raise RuntimeError(f"Invariance Fit Failed: {result.message}")

    tau, mu, s = _unpack(result.x, cuts)
    return (tau - mu[:, None]) * np.exp(-s[:, None] / 2), mu, s


def _fit_item(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = _empirical(counts)
    mu = np.full(len(a), np.nan)
    s = mu.copy()
    active = counts.sum(axis=0) > 0
    reduced = counts[:, active]
    observed = reduced > 0
    # singletons, adjacent pairs, and the two extremes have saturated boundary fits
    n = observed.sum(axis=1)
    regular = n > 2

    if reduced.shape[1] > 2:
        adjacent = (observed[:, :-1] & observed[:, 1:]).any(axis=1)
        regular |= (n == 2) & ~adjacent & ~(observed[:, 0] & observed[:, -1])

    if regular.any():
        informative = reduced[regular]

        if (informative.sum(axis=0) == 0).any():
            fitted, location, log_scale = _fit_item(informative)
        else:
            fitted, location, log_scale = _regular_fit(informative)

        extended = np.pad(fitted, ((0, 0), (1, 1)), constant_values=0)
        extended[:, 0], extended[:, -1] = -np.inf, np.inf
        a[regular] = extended[:, active.cumsum()[:-1]]

        if regular[0]:
            mu[regular], s[regular] = location, log_scale

    mu[0] = s[0] = 0.0
    return a, mu, s


def fit_thresholds(survey: Survey) -> ThresholdFit:
    """Fit Invariant Margins Using Available Responses in Each Fielded Year."""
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
        empirical = _empirical(counts)
        a, mu, s = _fit_item(counts)
        cuts.extend(
            (int(year), item, k, x, y)
            for year, row, raw in zip(years, a, empirical, strict=True)
            for k, (x, y) in enumerate(zip(row, raw, strict=True), 1)
        )

        if categories > 2:
            scales.extend(
                (int(year), item, m, v) for year, m, v in zip(years, mu, s, strict=True)
            )

        if categories > 3:
            mask = counts.sum(axis=1) > 0
            n = counts[mask]
            sat = xlogy(n, n / n.sum(axis=1, keepdims=True)).sum()
            restricted = xlogy(n, _probabilities(a[mask])).sum()
            diagnostics.append(
                (
                    item,
                    max(0.0, 2 * (sat - restricted)),
                    (categories - 3) * (len(years) - 1),
                )
            )

    key = {"year": pl.Int64, "item": pl.String}
    table = (
        pl.DataFrame(
            cuts,
            schema={
                **key,
                "cut": pl.Int64,
                "a": pl.Float64,
                "unrestricted": pl.Float64,
            },
            orient="row",
        )
        .fill_nan(None)
        .sort("year", "item", "cut")
    )
    base = table.filter(pl.col("year") == pl.col("year").min().over("item")).select(
        "item", "cut", tau="a"
    )
    return ThresholdFit(
        table.drop("unrestricted"),
        table.drop("a").rename({"unrestricted": "a"}),
        base,
        pl.DataFrame(
            scales, schema={**key, "mu": pl.Float64, "s": pl.Float64}, orient="row"
        )
        .fill_nan(None)
        .sort("year", "item"),
        pl.DataFrame(
            diagnostics,
            schema={"item": pl.String, "lr": pl.Float64, "df": pl.Int64},
            orient="row",
        ),
    )

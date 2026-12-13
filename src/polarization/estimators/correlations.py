from collections.abc import Sequence
from itertools import combinations

import numpy as np
import polars as pl
from scipy.special import erfc, ndtr, roots_legendre, xlogy

from polarization.estimators.thresholds import ThresholdFit, _probabilities

_NODES, _WEIGHTS = roots_legendre(16)


class _Rectangles:
    """Evaluate Normal Rectangle Masses in Batches."""

    def __init__(self, a: np.ndarray, b: np.ndarray) -> None:
        self.independent = _probabilities(a)[:, :, None] * _probabilities(b)[:, None, :]
        self.a, self.b = a, b
        x, y = a[:, :, None], b[:, None, :]
        self.finite = np.isfinite(x) & np.isfinite(y)
        x, y = np.where(self.finite, x, 0), np.where(self.finite, y, 0)
        self.minus = (x - y) ** 2 / 4
        self.plus = (x + y) ** 2 / 4

    def _integrand(self, r: np.ndarray) -> np.ndarray:
        return np.where(
            self.finite, np.exp(-self.minus / (1 - r) - self.plus / (1 + r)), 0
        ) / (2 * np.pi)

    def evaluate(self, rho: np.ndarray) -> np.ndarray:
        # integrate in arcsin(rho) to remove the square-root singularity
        angle = np.arcsin(rho)[:, None, None]
        end = np.where(abs(rho) > 0.98, np.sign(rho), 0)[:, None, None]
        start = end * (np.pi / 2)
        half = (angle - start) / 2
        corners = np.zeros_like(self.minus)

        # near an endpoint, almost coincident cuts give a narrow boundary layer.
        # integrate its leading exponential analytically and quadrature the remainder.
        endpoint = bool(end.any())

        if endpoint:
            near = np.where(end > 0, self.minus, self.plus)
            far = np.where(end > 0, self.plus, self.minus)
            width = np.sqrt(2 * near)
            height = np.where(
                self.finite & (end != 0), np.exp(-far / 2 - near / 6) / (2 * np.pi), 0
            )
            span = np.abs(2 * half)
            scaled = width / np.where(span > 0, span, 1)
            corners += (
                2
                * height
                * (np.exp(-(scaled**2)) - np.sqrt(np.pi) * scaled * erfc(scaled))
            )

        for node, weight in zip(_NODES, _WEIGHTS, strict=True):
            offset = (1 + node) * half
            r = np.sin(start + offset)
            integrand = self._integrand(np.clip(r, -1 + 1e-15, 1 - 1e-15))

            if endpoint:
                scaled = width / np.where(offset != 0, offset, 1)
                integrand -= height * np.exp(-(scaled**2))

            corners += weight * integrand

        base = self.independent

        if endpoint:
            # at either endpoint the two latent ranks coincide up to reversal
            u = np.pad(ndtr(self.a), ((0, 0), (1, 1)), constant_values=(0, 1))[
                :, :, None
            ]
            v = np.pad(
                np.where(end[:, 0, :] < 0, ndtr(-self.b), ndtr(self.b)),
                ((0, 0), (1, 1)),
                constant_values=(0, 1),
            )[:, None, :]
            v[:, :, 0] = end[:, 0, :] < 0
            v[:, :, -1] = end[:, 0, :] >= 0
            lower = np.maximum(u[:, :-1], np.minimum(v[:, :, :-1], v[:, :, 1:]))
            upper = np.minimum(u[:, 1:], np.maximum(v[:, :, :-1], v[:, :, 1:]))
            base = np.where(end != 0, (upper - lower).clip(min=0), base)

        def cells(values: np.ndarray) -> np.ndarray:
            return np.diff(
                np.diff(np.pad(values, ((0, 0), (1, 1), (1, 1))), axis=1), axis=2
            )

        return (base + cells(corners * half)).clip(min=0)


def _fit_batch(counts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rectangles = _Rectangles(a, b)

    def likelihood(rho: np.ndarray) -> np.ndarray:
        mass = rectangles.evaluate(rho)
        return xlogy(counts, mass).sum(axis=(1, 2))

    # sparse tables can have multiple modes or attain their maximum at an endpoint
    grid = np.sin(np.linspace(-np.pi / 2, np.pi / 2, 15))
    values = np.stack([likelihood(np.full(len(a), r)) for r in grid])
    best = values.argmax(axis=0)
    lo = grid[(best - 1).clip(min=0)]
    hi = grid[(best + 1).clip(max=len(grid) - 1)]
    fraction = (np.sqrt(5) - 1) / 2
    x = hi - fraction * (hi - lo)
    y = lo + fraction * (hi - lo)
    fx, fy = likelihood(x), likelihood(y)

    for _ in range(36):
        left = fx >= fy
        lo, hi = np.where(left, lo, x), np.where(left, y, hi)
        trial = np.where(left, hi - fraction * (hi - lo), lo + fraction * (hi - lo))
        value = likelihood(trial)
        x, y = np.where(left, trial, y), np.where(left, x, trial)
        fx, fy = np.where(left, value, fy), np.where(left, fx, value)

    peak = values.max(axis=0)
    rho = np.where(np.maximum(fx, fy) > peak, np.where(fx >= fy, x, y), grid[best])
    flat = peak - values.min(axis=0) <= 1e-13 * counts.sum(axis=(1, 2))
    return np.where(flat, np.nan, rho)


def fit_correlations(margins: pl.DataFrame, thresholds: ThresholdFit) -> pl.DataFrame:
    """Fit Each Fielded Pair With Its Invariant Standardized Thresholds."""
    schema = {
        "year": pl.Int64,
        "item_a": pl.String,
        "item_b": pl.String,
        "rho": pl.Float64,
    }
    keys = ["year", "item_a", "item_b"]
    cuts = thresholds.standardized.sort("cut").group_by("year", "item").agg("a")
    pairs = [
        (year, i, j, a, b)
        for (year,), group in cuts.sort("item")
        .partition_by("year", as_dict=True)
        .items()
        for (i, a), (j, b) in combinations(group.select("item", "a").iter_rows(), 2)
    ]
    grid = pl.DataFrame(
        pairs,
        schema={
            **{k: schema[k] for k in keys},
            "a": pl.List(pl.Float64),
            "b": pl.List(pl.Float64),
        },
        orient="row",
    ).with_row_index("pair")
    cells = grid.select(*keys, "pair").join(margins, on=keys, validate="1:m")
    counts = cells.group_by("pair").agg("response_a", "response_b", "weight")
    batches = grid.join(counts, on="pair", validate="1:1").with_columns(
        na=pl.col("a").list.len(), nb=pl.col("b").list.len()
    )
    result = np.full(len(grid), np.nan)

    for (na, nb), group in batches.partition_by("na", "nb", as_dict=True).items():
        for batch in group.iter_slices(1024):
            a = np.array(batch["a"].to_list())
            b = np.array(batch["b"].to_list())
            tables = np.zeros((len(batch), na + 1, nb + 1))
            lengths = batch["weight"].list.len().to_numpy()
            tables[
                np.repeat(np.arange(len(batch)), lengths),
                batch["response_a"].explode(empty_as_null=False).to_numpy() - 1,
                batch["response_b"].explode(empty_as_null=False).to_numpy() - 1,
            ] = batch["weight"].explode(empty_as_null=False).to_numpy()
            result[batch["pair"].to_numpy()] = _fit_batch(tables, a, b)

    return grid.select(*keys, rho=pl.Series(result, nan_to_null=True)).sort(keys)


def correlation_array(
    correlations: pl.DataFrame, items: Sequence[str], years: Sequence[int] | None = None
) -> np.ndarray:
    """Order Matrices by Year and Item, Preserving Unobserved Pairs as NaN."""
    ordered = (
        correlations["year"].unique().sort().to_list() if years is None else list(years)
    )
    t = {year: i for i, year in enumerate(ordered)}
    j = {name: i for i, name in enumerate(items)}
    array = np.full((len(t), len(j), len(j)), np.nan)
    diag = np.arange(len(j))
    array[:, diag, diag] = 1

    for year, a, b, rho in correlations.iter_rows():
        if year in t and a in j and b in j:
            array[t[year], j[a], j[b]] = array[t[year], j[b], j[a]] = rho

    return array

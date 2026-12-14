from collections.abc import Sequence
from itertools import combinations

import numpy as np
import polars as pl
from scipy.integrate import tanhsinh
from scipy.special import erfc, log_ndtr, ndtr, roots_legendre

from polarization.estimators.thresholds import ThresholdFit, _probabilities

_NODES, _WEIGHTS = roots_legendre(16)


def _log_conditional_integrand(
    x: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rho: np.ndarray,
    sd: np.ndarray,
) -> np.ndarray:
    lo, hi = (lower - rho * x) / sd, (upper - rho * x) / sd
    # reflect positive intervals before subtracting log cdfs
    lo, hi = np.where(lo > 0, -hi, lo), np.where(lo > 0, -lo, hi)
    small, large = log_ndtr(lo), log_ndtr(hi)
    return large + np.log(-np.expm1(small - large)) - x**2 / 2


class _Rectangles:
    """Evaluate Normal Rectangle Masses in Batches."""

    def __init__(self, a: np.ndarray, b: np.ndarray) -> None:
        self.independent = _probabilities(a)[:, :, None] * _probabilities(b)[:, None, :]
        self.x = np.pad(a, ((0, 0), (1, 1)), constant_values=(-np.inf, np.inf))
        self.y = np.pad(b, ((0, 0), (1, 1)), constant_values=(-np.inf, np.inf))
        self.nonempty = (self.x[:, :-1] < self.x[:, 1:])[:, :, None] & (
            self.y[:, :-1] < self.y[:, 1:]
        )[:, None, :]
        x, y = a[:, :, None], b[:, None, :]
        self.finite = np.isfinite(x) & np.isfinite(y)
        x, y = np.where(self.finite, x, 0), np.where(self.finite, y, 0)
        self.minus = (x - y) ** 2 / 4
        self.plus = (x + y) ** 2 / 4

    def _integrand(self, r: np.ndarray) -> np.ndarray:
        return np.where(
            self.finite, np.exp(-self.minus / (1 - r) - self.plus / (1 + r)), 0
        ) / (2 * np.pi)

    def _corner_mass(self, rho: np.ndarray) -> np.ndarray:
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
            u = ndtr(self.x[:, :, None])
            v = ndtr(np.where(end < 0, -self.y[:, None, :], self.y[:, None, :]))
            lower = np.maximum(u[:, :-1], np.minimum(v[:, :, :-1], v[:, :, 1:]))
            upper = np.minimum(u[:, 1:], np.maximum(v[:, :, :-1], v[:, :, 1:]))
            base = np.where(end != 0, (upper - lower).clip(min=0), base)

        def cells(values: np.ndarray) -> np.ndarray:
            return np.diff(
                np.diff(np.pad(values, ((0, 0), (1, 1), (1, 1))), axis=1), axis=2
            )

        return (base + cells(corners * half)).clip(min=0)

    def evaluate(self, rho: np.ndarray) -> np.ndarray:
        return np.exp(self.log_mass(rho, self.nonempty))

    def log_mass(self, rho: np.ndarray, occupied: np.ndarray) -> np.ndarray:
        mass = self._corner_mass(rho)
        # corner differences have absolute quadrature and roundoff error
        tail = occupied & (mass < 1e-7) & self.nonempty & (abs(rho) < 1)[:, None, None]
        with np.errstate(divide="ignore"):
            result = np.log(mass)

        if tail.any():
            pair, i, j = np.nonzero(tail)
            x, y = self.x, self.y
            r = rho[pair]
            sd = np.sqrt((1 - r) * (1 + r))

            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                integral = tanhsinh(
                    _log_conditional_integrand,
                    x[pair, i],
                    x[pair, i + 1],
                    args=(y[pair, j], y[pair, j + 1], r, sd),
                    log=True,
                    rtol=np.log(1e-10),
                )
            result[tail] = integral.integral - np.log(2 * np.pi) / 2

        return result


def _log_posterior(
    rectangles: _Rectangles, counts: np.ndarray, rho: np.ndarray
) -> np.ndarray:
    occupied = counts > 0
    log_mass = rectangles.log_mass(rho, occupied)
    return (counts * np.where(occupied, log_mass, 0)).sum(axis=(1, 2)) + np.log1p(
        -(rho**2)
    )


def _fit_batch(counts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rectangles = _Rectangles(a, b)
    grid = np.sin(np.linspace(-np.pi / 2, np.pi / 2, 15))
    values = np.full((len(grid), len(a)), -np.inf)

    for k, r in enumerate(grid[1:-1], 1):
        values[k] = _log_posterior(rectangles, counts, np.full(len(a), r))

    peaks = (values[1:-1] >= values[:-2]) & (values[1:-1] >= values[2:])
    k, pair = np.nonzero(peaks & np.isfinite(values[1:-1]))
    k += 1
    lo, hi = grid[k - 1], grid[k + 1]
    candidates = _Rectangles(a[pair], b[pair])
    tables = counts[pair]

    def likelihood(rho: np.ndarray) -> np.ndarray:
        return _log_posterior(candidates, tables, rho)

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

    score = np.maximum(fx, fy)
    rho = np.where(fx >= fy, x, y)
    rho = np.where(score > values[k, pair], rho, grid[k])
    score = np.maximum(score, values[k, pair])
    peak = np.full(len(a), -np.inf)
    np.maximum.at(peak, pair, score)
    best = score == peak[pair]
    result = np.full(len(a), np.nan)
    result[pair[best]] = rho[best]
    identified = np.isfinite(a).any(axis=1) & np.isfinite(b).any(axis=1)
    return np.where(identified, result, np.nan)


def _cell_influences(
    tables: np.ndarray, a: np.ndarray, b: np.ndarray, rho: np.ndarray
) -> np.ndarray:
    rectangles = _Rectangles(a, b)
    occupied = tables > 0
    log_mass = np.where(occupied, rectangles.log_mass(rho, occupied), 0)
    r = rho[:, None, None]
    log_density = (
        -rectangles.minus / (1 - r)
        - rectangles.plus / (1 + r)
        - np.log(2 * np.pi)
        - np.log1p(-(r**2)) / 2
    )
    log_slope = (
        r / (1 - r**2)
        - rectangles.minus / (1 - r) ** 2
        + rectangles.plus / (1 + r) ** 2
    )
    padding = ((0, 0), (1, 1), (1, 1))
    density = np.pad(
        np.where(rectangles.finite, log_density, -np.inf),
        padding,
        constant_values=-np.inf,
    )
    slope = np.pad(log_slope, padding)
    score = np.zeros_like(log_mass)
    second = np.zeros_like(log_mass)

    # divide each corner density by the cell mass in log space before differencing
    for i, j, sign in ((0, 0, 1), (0, 1, -1), (1, 0, -1), (1, 1, 1)):
        corner = np.s_[:, i : i + tables.shape[1], j : j + tables.shape[2]]
        ratio = np.exp(np.where(occupied, density[corner] - log_mass, -np.inf))
        score += sign * ratio
        second += sign * ratio * slope[corner]

    curvature = score**2 - second
    information = (tables * curvature).sum(axis=(1, 2)) + 2 * (1 + rho**2) / (
        1 - rho**2
    ) ** 2
    return score / information[:, None, None]


def fit_correlations(
    margins: pl.DataFrame, thresholds: ThresholdFit, *, influences: bool = False
) -> pl.DataFrame:
    """Fit Pair Correlations and Optionally Return Cell Influences in Row-Major Order."""
    key_schema = {"year": pl.Int64, "item_a": pl.String, "item_b": pl.String}
    keys = list(key_schema)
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
            **key_schema,
            "a": pl.List(pl.Float64),
            "b": pl.List(pl.Float64),
        },
        orient="row",
    ).with_row_index("pair")
    cells = grid.select(*keys, "pair").join(margins, on=keys, validate="1:m")
    counts = cells.group_by("pair").agg(
        "response_a", "response_b", "weight", pl.col("n").sum()
    )
    batches = grid.join(counts, on="pair", validate="1:1").with_columns(
        na=pl.col("a").list.len(), nb=pl.col("b").list.len()
    )
    result = np.full(len(grid), np.nan)

    cell_scores = [
        grid.head(0).select("pair", influence=pl.lit(None, pl.List(pl.Float64)))
    ]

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
            indices = batch["pair"].to_numpy()
            rho = _fit_batch(tables, a, b)
            result[indices] = rho

            if influences:
                valid = np.isfinite(rho)
                scores = _cell_influences(tables[valid], a[valid], b[valid], rho[valid])

                packed = pl.Series(
                    "influence", scores.reshape(len(scores), (na + 1) * (nb + 1))
                ).arr.to_list()
                cell_scores.append(
                    batch.filter(valid).select("pair").with_columns(packed)
                )

    extra = []

    if influences:
        grid = grid.join(
            pl.concat(cell_scores),
            on="pair",
            how="left",
            validate="1:1",
            maintain_order="left",
        ).with_columns(
            width=pl.col("b").list.len() + 1,
        )
        extra = ["influence", "width"]

    return (
        grid.with_columns(rho=pl.Series(result, nan_to_null=True))
        .join(counts.select("pair", "n"), on="pair", how="left", validate="1:1")
        .select(*keys, "rho", *extra, n=pl.col("n").fill_null(0))
        .sort(keys)
    )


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

    for year, a, b, rho in correlations.select(
        "year", "item_a", "item_b", "rho"
    ).iter_rows():
        if year in t and a in j and b in j:
            array[t[year], j[a], j[b]] = array[t[year], j[b], j[a]] = rho

    return array

from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
from scipy.optimize.elementwise import find_minimum

from polarization.estimators.measurement import (
    MIN_CUTS,
    pair_influences,
    pair_posterior,
)
from polarization.estimators.thresholds import ThresholdFit


def _fit_batch(counts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    grid = np.arctanh(
        np.sin(np.linspace(-np.pi / 2, np.pi / 2, 15)).clip(-1 + 1e-16, 1 - 1e-16)
    )
    values = np.full((len(grid), len(a)), np.inf)

    for k, r in enumerate(grid[1:-1], 1):
        values[k] = -pair_posterior(np.full(len(a), np.tanh(r)), a, b, counts)

    def objective(z: np.ndarray, pair: np.ndarray) -> np.ndarray:
        # reuse all three bracket values, including the zero-density endpoints
        k = np.searchsorted(grid, z)
        trial = z != grid[k]
        result = np.minimum(values[k, pair], 1e100)

        if trial.any():
            idx = pair[trial]
            result[trial] = -pair_posterior(
                np.tanh(z[trial]), a[idx], b[idx], counts[idx]
            )

        return result

    peaks = (values[1:-1] <= values[:-2]) & (values[1:-1] <= values[2:])
    k, pair = np.nonzero(peaks & np.isfinite(values[1:-1]))
    result = np.full(len(a), np.nan)

    if len(pair):
        modes = find_minimum(
            objective,
            (grid[k], grid[k + 1], grid[k + 2]),
            args=(pair,),
            tolerances={"xatol": 2e-8, "fatol": 0, "frtol": 0},
        )
        if not np.all(modes.success):
            raise RuntimeError(
                f"Correlation Fit Failed: {modes.status[~modes.success]}"
            )

        best = np.full(len(a), np.inf)
        np.minimum.at(best, pair, modes.f_x)
        take = modes.f_x == best[pair]
        result[pair[take]] = np.tanh(modes.x[take])

    return np.where(
        np.isfinite(a).any(axis=1) & np.isfinite(b).any(axis=1), result, np.nan
    )


def fit_correlations(margins: pl.DataFrame, thresholds: ThresholdFit) -> pl.DataFrame:
    """Fit Pair Correlations and Return Cell and Cut Influences in Row-Major Order."""
    keys = ["year", "item_a", "item_b"]
    cuts = thresholds.standardized.sort("cut").group_by("year", "item").agg("a")
    grid = (
        cuts.rename({"item": "item_a"})
        .join(cuts.rename({"item": "item_b", "a": "b"}), on="year", validate="m:m")
        .filter(pl.col("item_a") < pl.col("item_b"))
        .with_row_index("pair")
    )
    cells = grid.select(*keys, "pair").join(margins, on=keys, validate="1:m")
    counts = cells.group_by("pair").agg(
        "response_a", "response_b", "weight", pl.col("n").sum()
    )
    batches = grid.join(counts, on="pair", validate="1:1").with_columns(
        na=pl.col("a").list.len(), nb=pl.col("b").list.len()
    )
    result = np.full(len(grid), np.nan)

    cell_scores: list[list[float] | None] = [None] * len(grid)
    sensitivities: list[list[float] | None] = [None] * len(grid)

    def blocks() -> Iterable[tuple[int, int, pl.DataFrame]]:
        groups = batches.group_by(pl.col("na", "nb").clip(lower_bound=MIN_CUTS))
        for (left, right), group in groups:
            cells_per_pair = (left + 1) * (right + 1)
            for batch in group.iter_slices(max(1, min(4096, 400000 // cells_per_pair))):
                yield left, right, batch

    def fit_block(block: tuple[int, int, pl.DataFrame]) -> None:
        left, right, batch = block
        a, b = (
            np.asarray(
                [row + [np.inf] * (width - len(row)) for row in batch[name].to_list()]
            )
            for name, width in (("a", left), ("b", right))
        )
        tables = np.zeros((len(batch), left + 1, right + 1))
        lengths = batch["weight"].list.len().to_numpy()
        tables[
            np.repeat(np.arange(len(batch)), lengths),
            batch["response_a"].explode(empty_as_null=False).to_numpy() - 1,
            batch["response_b"].explode(empty_as_null=False).to_numpy() - 1,
        ] = batch["weight"].explode(empty_as_null=False).to_numpy()
        rho = _fit_batch(tables, a, b)
        result[batch["pair"].to_numpy()] = rho

        valid = np.isfinite(rho)

        if valid.any():
            cell, da, db = pair_influences(
                rho[valid], a[valid], b[valid], tables[valid]
            )
            for (index, na, nb), score, x, y in zip(
                batch.filter(valid).select("pair", "na", "nb").iter_rows(),
                cell,
                da,
                db,
                strict=True,
            ):
                cell_scores[index] = score[: na + 1, : nb + 1].ravel().tolist()
                sensitivities[index] = x[:na].tolist() + y[:nb].tolist()

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fit_block, blocks()))

    grid = grid.with_columns(
        pl.Series("influence", cell_scores, dtype=pl.List(pl.Float64)),
        pl.Series("sensitivity", sensitivities, dtype=pl.List(pl.Float64)),
        width=pl.col("b").list.len() + 1,
    )
    return (
        grid.with_columns(rho=pl.Series(result, nan_to_null=True))
        .join(counts.select("pair", "n"), on="pair", how="left", validate="1:1")
        .select(
            *keys,
            "rho",
            "influence",
            "sensitivity",
            "width",
            n=pl.col("n").fill_null(0),
        )
        .sort(keys)
    )


def correlation_array(
    correlations: pl.DataFrame, items: Sequence[str], years: Sequence[int]
) -> np.ndarray:
    """Order Matrices by Year and Item, Preserving Unobserved Pairs as NaN."""
    t = {year: i for i, year in enumerate(years)}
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

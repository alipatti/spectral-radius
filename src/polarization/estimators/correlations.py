from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import jax
import numpy as np
import polars as pl
from scipy.optimize.elementwise import find_minimum

from polarization.estimators.measurement import (
    MIN_CUTS,
    _blocks,
    pair_derivatives,
    pair_likelihood,
)
from polarization.estimators.thresholds import ThresholdFit


def pair_posterior(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    return pair_likelihood(r, a, b, counts) + np.log1p(-r * r)


@jax.enable_x64()
def pair_influences(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blocks = [(n, pair_derivatives(*args)) for n, args in _blocks(r, a, b, counts)]
    score, information, left, right = (
        np.concatenate([np.asarray(outputs[k])[:n] for n, outputs in blocks])
        for k in range(4)
    )
    information += 2 * (1 + r * r) / (1 - r * r) ** 2
    na, nb = counts.shape[1:]
    return (
        score[:, :na, :nb] / information[:, None, None],
        left[:, : na - 1] / information[:, None],
        right[:, : nb - 1] / information[:, None],
    )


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


@dataclass(frozen=True)
class PairBlock:
    """Carry Fitted Pairs and Their Derivatives in Survey Item Coordinates."""

    year: int
    left: np.ndarray
    right: np.ndarray
    rho: np.ndarray
    cell: np.ndarray
    da: np.ndarray
    db: np.ndarray


def fit_correlations(
    margins: pl.DataFrame, thresholds: ThresholdFit
) -> list[PairBlock]:
    """Fit Pair Correlations and Return Cell and Cut Influences in Row-Major Order."""
    keys = ["year", "item_a", "item_b"]
    cuts = thresholds.standardized.sort("cut").group_by("year", "item").agg("a")
    grid = (
        cuts.rename({"item": "item_a"})
        .join(cuts.rename({"item": "item_b", "a": "b"}), on="year", validate="m:m")
        .filter(pl.col("item_a") < pl.col("item_b"))
        .with_row_index("pair")
    )
    names = sorted(thresholds.items)
    cells = grid.select(*keys, "pair").join(margins, on=keys, validate="1:m")
    counts = cells.group_by("pair").agg("response_a", "response_b", "weight")
    batches = grid.join(counts, on="pair", validate="1:1").with_columns(
        na=pl.col("a").list.len(), nb=pl.col("b").list.len()
    )

    def blocks() -> Iterable[tuple[int, int, pl.DataFrame]]:
        groups = batches.group_by(pl.col("na", "nb").clip(lower_bound=MIN_CUTS))
        for (left, right), group in groups:
            cells_per_pair = (left + 1) * (right + 1)
            for batch in group.iter_slices(max(1, min(4096, 400000 // cells_per_pair))):
                yield left, right, batch

    def fit_block(block: tuple[int, int, pl.DataFrame]) -> list[PairBlock]:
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
        if not np.isfinite(rho).all():
            invalid = batch.filter(~np.isfinite(rho)).select(keys)
            raise ValueError(f"Unidentified Correlations: {invalid.head(5).rows()}")

        cell, da, db = pair_influences(rho, a, b, tables)
        years = batch["year"].to_numpy()
        i, j = (np.searchsorted(names, batch[k]) for k in ("item_a", "item_b"))
        result = []
        for year in np.unique(years):
            rows = np.flatnonzero(years == year)
            for start in range(0, len(rows), 64):
                take = rows[start : start + 64]
                result.append(
                    PairBlock(
                        year,
                        i[take],
                        j[take],
                        rho[take],
                        cell[take],
                        da[take],
                        db[take],
                    )
                )
        return result

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [block for fitted in pool.map(fit_block, blocks()) for block in fitted]

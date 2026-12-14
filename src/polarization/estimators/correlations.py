from collections.abc import Iterator

import numpy as np
from scipy.optimize.elementwise import find_minimum

from polarization.data.design import SurveyYear
from polarization.data.margins import pair_counts
from polarization.estimators.measurement import pair_derivatives, pair_likelihood
from polarization.estimators.thresholds import ItemFit


def pair_posterior(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    return pair_likelihood(r, a, b, counts) + np.log1p(-r * r)


def pair_influences(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    score, information, left, right = pair_derivatives(r, a, b, counts)
    information += 2 * (1 + r * r) / (1 - r * r) ** 2
    return (
        score / information[:, None, None],
        left / information[:, None],
        right / information[:, None],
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


def fitted_pairs(
    design: SurveyYear, fits: dict[str, ItemFit], left: np.ndarray, right: np.ndarray
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Fit Occupied Pair Tables in Annual Upper-Triangle Coordinates."""
    weighted = pair_counts(design)
    cuts = [
        fits[item].a[np.searchsorted(fits[item].years, design.year)]
        for item in design.items
    ]
    widths = design.categories - 1
    shapes = np.column_stack((widths[left], widths[right]))
    for na, nb in np.unique(shapes, axis=0):
        indices = np.flatnonzero((shapes == (na, nb)).all(axis=1))
        size = min(4096, max(1, 400000 // ((na + 1) * (nb + 1))))
        for start in range(0, len(indices), size):
            pairs = indices[start : start + size]
            i, j = left[pairs], right[pairs]
            rows = design.offsets[i, None] + np.arange(na + 1)
            columns = design.offsets[j, None] + np.arange(nb + 1)
            tables = weighted[rows[:, :, None], columns[:, None, :]]
            a = np.stack([cuts[k] for k in i])
            b = np.stack([cuts[k] for k in j])
            joint = tables.any(axis=(1, 2))
            if not joint.any():
                continue
            pairs, tables, a, b = pairs[joint], tables[joint], a[joint], b[joint]
            rho = _fit_batch(tables, a, b)
            if not np.isfinite(rho).all():
                invalid = [
                    (design.year, design.items[left[k]], design.items[right[k]])
                    for k in pairs[~np.isfinite(rho)][:5]
                ]
                raise ValueError(f"Unidentified Correlations: {invalid}")

            cell, da, db = pair_influences(rho, a, b, tables)
            for k in range(0, len(pairs), 64):
                part = slice(k, k + 64)
                yield pairs[part], rho[part], cell[part], da[part], db[part]

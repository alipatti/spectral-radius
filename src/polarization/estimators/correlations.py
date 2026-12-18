import numpy as np
from scipy.optimize.elementwise import find_minimum

from polarization.data.design import SurveyYear
from polarization.data.margins import pair_counts
from polarization.estimators.measurement import (
    pad_to,
    pair_derivatives,
    pair_likelihood,
)
from polarization.estimators.thresholds import ItemFit


def penalty_weight(counts: np.ndarray) -> np.ndarray:
    """Weight the Boundary Penalty by One Over Each Pair's Weighted Total.

    The penalty only keeps sparse tables off the boundary. At this weight it
    moves an interior mode by O(1 / n^2) rather than O(1 / n).
    """
    return 1 / counts.sum(axis=(-2, -1))


def pair_posterior(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    penalty = penalty_weight(counts) * np.log1p(-r * r)
    return pair_likelihood(r, a, b, counts) + penalty


def _penalized_derivatives(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    score, information, left, right = pair_derivatives(r, a, b, counts)
    information += penalty_weight(counts) * 2 * (1 + r * r) / (1 - r * r) ** 2
    return score, information, left, right


def pair_influences(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    score, information, left, right = _penalized_derivatives(r, a, b, counts)
    return (
        score / information[:, None, None],
        left / information[:, None],
        right / information[:, None],
    )


def _newton_step(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    cells, information, *_ = _penalized_derivatives(r, a, b, counts)
    score = np.where(counts > 0, counts * cells, 0).sum(axis=(1, 2))
    return (score - penalty_weight(counts) * 2 * r / (1 - r * r)) / information


# the search only has to land in the mode's newton basin: likelihood values
# cannot resolve a maximizer below the square root of their rounding error.
SEARCH_TOLERANCE = 1e-4
NEWTON_STEPS = 2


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
            tolerances={"xatol": SEARCH_TOLERANCE, "fatol": 0, "frtol": 0},
        )
        if not np.all(modes.success):
            raise RuntimeError(
                f"Correlation Fit Failed: {modes.status[~modes.success]}"
            )

        best = np.full(len(a), np.inf)
        np.minimum.at(best, pair, modes.f_x)
        take = modes.f_x == best[pair]
        result[pair[take]] = np.tanh(modes.x[take])

    identified = np.isfinite(a).any(axis=1) & np.isfinite(b).any(axis=1)
    fitted = np.flatnonzero(identified & np.isfinite(result))

    # solve the penalized score equation at the selected mode
    for _ in range(NEWTON_STEPS):
        result[fitted] += _newton_step(
            result[fitted], a[fitted], b[fitted], counts[fitted]
        )

    return np.where(identified, result, np.nan)


def _occupied_pairs(
    design: SurveyYear, fits: dict[str, ItemFit], left: np.ndarray, right: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit Occupied Pair Tables in Annual Upper-Triangle Coordinates."""
    # pad items to one width so that each year fits in a few large batches.
    # this assumes short scales: one wide item would pad every pair to its width.
    width = design.categories.max() - 1
    cuts = np.stack(
        [
            pad_to(
                fits[name].a[np.searchsorted(fits[name].years, design.year)],
                (width,),
                np.inf,
            )
            for name in design.items
        ]
    )
    cells = np.flatnonzero(np.arange(width + 1) < design.categories[:, None])
    weighted = np.zeros((len(cuts) * (width + 1),) * 2)
    weighted[np.ix_(cells, cells)] = pair_counts(design)
    weighted = weighted.reshape(len(cuts), width + 1, len(cuts), width + 1)

    tables = weighted[left, :, right]
    pairs = np.flatnonzero(tables.any(axis=(1, 2)))
    tables, a, b = tables[pairs], cuts[left[pairs]], cuts[right[pairs]]
    # bound the likelihood grid and solver workspace per worker
    rho = np.empty(len(pairs))
    for start in range(0, len(pairs), 32768):
        batch = slice(start, start + 32768)
        rho[batch] = _fit_batch(tables[batch], a[batch], b[batch])

    if not np.isfinite(rho).all():
        invalid = [
            (design.year, design.items[left[k]], design.items[right[k]])
            for k in pairs[~np.isfinite(rho)][:5]
        ]
        raise ValueError(f"Unidentified Correlations: {invalid}")

    return pairs, rho, a, b, tables


def fitted_pairs(
    design: SurveyYear, fits: dict[str, ItemFit], left: np.ndarray, right: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit Occupied Pairs With Their Score Cells and Cut Sensitivities."""
    pairs, rho, a, b, tables = _occupied_pairs(design, fits, left, right)
    return pairs, rho, *pair_influences(rho, a, b, tables)


def pair_correlations(design: SurveyYear, fits: dict[str, ItemFit]) -> np.ndarray:
    """Fit the Annual Upper Triangle, NaN Where No One Answered Both Items."""
    left, right = np.triu_indices(len(design.items), 1)
    pairs, rho, *_ = _occupied_pairs(design, fits, left, right)
    result = np.full(len(left), np.nan)
    result[pairs] = rho
    return result

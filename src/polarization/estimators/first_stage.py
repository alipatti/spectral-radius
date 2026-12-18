from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

import numpy as np

from polarization.data.design import Replicates, jackknife_replicates, prepare_years
from polarization.data.survey import Survey
from polarization.estimators.correction import Correction
from polarization.estimators.correlations import pair_correlations
from polarization.estimators.measurement import Link
from polarization.estimators.sampling import (
    CutProjection,
    KernelFit,
    cluster_rows,
    cut_projection,
    fit_year_kernel,
    sampling_covariance,
)
from polarization.estimators.thresholds import ItemFit, fit_thresholds
from polarization.estimators.walk import ScaleObservations


class MissingPairsError(ValueError):
    """Some Item Pairs Have No Joint Respondents."""


@dataclass(frozen=True)
class FirstStage:
    """Store Labeled Marginal Estimates, Their Walk Inputs, and Jackknife Refits."""

    years: np.ndarray
    items: tuple[str, ...]
    thresholds: dict[str, ItemFit]
    kernels: tuple[KernelFit, ...]
    scales: ScaleObservations
    projections: tuple[CutProjection, ...]
    """Each year's map from cut parameters to shared influence rows."""
    correction: Correction = "iterated"
    """Estimate of the bias of plug-in functionals."""
    replicates: Replicates | None = None
    """Jackknife replicates, None under other corrections."""
    replicate_thresholds: tuple[dict[str, ItemFit], ...] = ()
    """Thresholds refit under each jackknife replicate."""

    @property
    def coefficients(self) -> np.ndarray | None:
        return None if self.replicates is None else self.replicates.coefficients

    @property
    def concentration(self) -> np.ndarray:
        """Average Corrected Squared Correlations Including the Unit Diagonal."""
        return np.array([k.corrected(self.correction).mean() for k in self.kernels])


def fit_first_stage(
    survey: Survey,
    free_items: Collection[str] = (),
    *,
    link: Link = "probit",
    correction: Correction = "iterated",
) -> FirstStage:
    """Fit Balanced Item and Pair Margins and the Joint Scale Sandwich.

    Items in `free_items` keep year-specific cuts and leave their scale to the
    walk. The jackknife correction also refits the thresholds and pair
    correlations under each grouped jackknife replicate.
    """
    designs = prepare_years(survey)
    items = tuple(survey.items["item"].unique().sort())
    missing = [
        (design.year, item)
        for design in designs
        for item in sorted(set(items).difference(design.items))
    ]
    if missing:
        raise ValueError(f"{len(missing)} Missing Item-Year Keys: {missing[:5]}")

    if unknown := sorted(set(free_items).difference(items)):
        raise ValueError(f"Free Items Not in Survey: {unknown}")

    thresholds = fit_thresholds(designs, free_items, link=link)
    rows = cluster_rows(designs)
    scales, cuts = sampling_covariance(thresholds, designs, rows)
    projections = tuple(cut_projection(design, cuts, rows) for design in designs)
    replicates = jackknife_replicates(designs) if correction == "jackknife" else None
    refits = []

    with ThreadPoolExecutor(max_workers=4) as pool:
        kernels = tuple(
            pool.map(partial(fit_year_kernel, fits=thresholds), designs, projections)
        )

        # replicates run one after another, each fitting its years in the pool
        for reweighted in replicates.reweighted(designs) if replicates else ():
            fits = fit_thresholds(reweighted, free_items, link=link)
            refits.append(
                (
                    fits,
                    list(pool.map(partial(pair_correlations, fits=fits), reweighted)),
                )
            )

    years = np.array([design.year for design in designs])
    missing_pairs = [
        (year, items[kernel.left[j]], items[kernel.right[j]])
        for year, kernel in zip(years.tolist(), kernels, strict=True)
        for j in np.flatnonzero(np.isnan(kernel.rho))
    ]
    if missing_pairs:
        raise MissingPairsError(
            f"{len(missing_pairs)} Pairs Without Joint Respondents: {missing_pairs[:5]}"
        )

    if replicates is not None:
        kernels = tuple(
            replace(
                kernel,
                replicates=np.array([rho[t] for _, rho in refits]).reshape(
                    len(refits), len(kernel.rho)
                ),
                coefficients=replicates.coefficients,
            )
            for t, kernel in enumerate(kernels)
        )

    return FirstStage(
        years,
        items,
        thresholds,
        kernels,
        scales,
        projections,
        correction,
        replicates,
        tuple(fits for fits, _ in refits),
    )

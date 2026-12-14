from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from polarization.data.design import prepare_years
from polarization.data.survey import Survey
from polarization.estimators.sampling import (
    KernelFit,
    cluster_rows,
    fit_year_kernel,
    sampling_covariance,
)
from polarization.estimators.thresholds import ItemFit, fit_thresholds
from polarization.estimators.walk import ScaleObservations


@dataclass(frozen=True)
class FirstStage:
    """Store Labeled Marginal Estimates and Their Walk Inputs."""

    years: np.ndarray
    items: tuple[str, ...]
    thresholds: dict[str, ItemFit]
    kernels: tuple[KernelFit, ...]
    scales: ScaleObservations


def fit_first_stage(survey: Survey, free_items: Collection[str] = ()) -> FirstStage:
    """Fit Balanced Item and Pair Margins and the Joint Scale Sandwich.

    Items in `free_items` keep year-specific cuts and leave their scale to the walk.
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

    thresholds = fit_thresholds(designs, free_items)
    rows = cluster_rows(designs)
    scales, cuts = sampling_covariance(thresholds, designs, rows)
    with ThreadPoolExecutor(max_workers=4) as pool:
        kernels = tuple(
            pool.map(
                lambda year: fit_year_kernel(year, thresholds, cuts, rows), designs
            )
        )
    years = np.array([design.year for design in designs])
    missing_pairs = [
        (year, items[kernel.left[j]], items[kernel.right[j]])
        for year, kernel in zip(years.tolist(), kernels, strict=True)
        for j in np.flatnonzero(np.isnan(kernel.rho))
    ]
    if missing_pairs:
        raise ValueError(
            f"{len(missing_pairs)} Pairs Without Joint Respondents: {missing_pairs[:5]}"
        )
    return FirstStage(years, items, thresholds, kernels, scales)

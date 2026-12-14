from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from polarization.data.design import prepare_years
from polarization.data.margins import pairwise_margins
from polarization.data.survey import Survey
from polarization.estimators.correlations import fit_correlations
from polarization.estimators.sampling import (
    KernelFit,
    fit_kernels,
    sampling_covariance,
)
from polarization.estimators.thresholds import ThresholdFit, fit_thresholds
from polarization.estimators.walk import ScaleObservations


@dataclass(frozen=True)
class FirstStage:
    """Store Labeled Marginal Estimates and Their Walk Inputs."""

    years: np.ndarray
    items: tuple[str, ...]
    thresholds: ThresholdFit
    kernels: tuple[KernelFit, ...]
    scales: ScaleObservations


def fit_first_stage(survey: Survey) -> FirstStage:
    """Fit Balanced Item and Pair Margins and the Joint Scale Sandwich."""
    designs = prepare_years(survey)
    items = tuple(survey.items["item"].unique().sort())
    missing = [
        (year, item)
        for year, design in designs.items()
        for item in sorted(set(items).difference(design.items))
    ]
    if missing:
        raise ValueError(f"{len(missing)} Missing Item-Year Keys: {missing[:5]}")

    with ThreadPoolExecutor(max_workers=1) as pool:
        margins = pool.submit(pairwise_margins, designs)
        thresholds = fit_thresholds(designs)
        sandwich = pool.submit(sampling_covariance, thresholds, designs)
        pairs = fit_correlations(margins.result(), thresholds)
    scales, cuts = sandwich.result()
    kernels = fit_kernels(designs, cuts, pairs)
    missing_pairs = [
        (year, items[kernel.left[j]], items[kernel.right[j]])
        for year, kernel in zip(designs, kernels, strict=True)
        for j in np.flatnonzero(np.isnan(kernel.rho))
    ]
    if missing_pairs:
        raise ValueError(
            f"{len(missing_pairs)} Pairs Without Joint Respondents: {missing_pairs[:5]}"
        )
    return FirstStage(np.array(list(designs)), items, thresholds, kernels, scales)

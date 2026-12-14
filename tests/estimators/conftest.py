from collections.abc import Callable

import numpy as np
import pytest

from polarization.data.design import prepare_years
from polarization.data.simulated import (
    CLUSTERED,
    SimulationConfig,
    Truth,
    draw_parameters,
    simulate,
    simulate_responses,
)
from polarization.data.survey import Survey
from polarization.estimators.first_stage import FirstStage, fit_first_stage
from polarization.estimators.sampling import cluster_rows, sampling_covariance
from polarization.estimators.thresholds import fit_thresholds


@pytest.fixture(scope="session")
def recovery() -> tuple[FirstStage, Truth]:
    """Fit Weighted Incomplete Surveys With Mixed Category Counts."""
    survey, truth = simulate(
        SimulationConfig(
            (1, 3, 6),
            {"a": 2, "b": 3, "c": 5},
            25000,
            design=CLUSTERED,
            missing_rate=0.15,
            seed=19,
        )
    )
    return fit_first_stage(survey), truth


@pytest.fixture(scope="module")
def monte_carlo(
    duplicate_within_psu: Callable[[Survey], Survey],
) -> tuple[np.ndarray, np.ndarray]:
    """Draw Independent Clustered Samples at Fixed Parameters."""
    n = 1200
    config = SimulationConfig(
        (1, 2, 4),
        {"a": 3, "b": 4},
        n,
        missing_rate=0.1,
        design=CLUSTERED,
        seed=33,
    )
    truth = draw_parameters(config)
    rng = np.random.default_rng(33)
    errors, variances = [], []

    for _ in range(300):
        sample = simulate_responses(truth, config, rng)
        survey = duplicate_within_psu(sample)
        years = prepare_years(survey)
        fit = fit_thresholds(years)
        sampling, _ = sampling_covariance(fit, years, cluster_rows(years))
        errors.append(sampling.values - truth.s[1:].ravel())
        variances.append(sampling.covariance)

    return np.stack(errors), np.stack(variances)

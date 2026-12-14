from collections.abc import Callable

import numpy as np
import pytest

from polarization.data.simulated import (
    SimulationConfig,
    Truth,
    draw_parameters,
    simulate,
    simulate_responses,
)
from polarization.data.survey import Survey
from polarization.estimators.sampling import (
    annual_clusters,
    cluster_membership,
    sampling_covariance,
)
from polarization.estimators.thresholds import (
    ThresholdFit,
    fit_thresholds,
)


@pytest.fixture(scope="session")
def recovery() -> tuple[Survey, Truth, ThresholdFit]:
    """Fit Weighted Incomplete Surveys With Mixed Category Counts."""
    survey, truth = simulate(
        SimulationConfig(
            (1, 3, 6),
            {"a": 2, "b": 3, "c": 5},
            25000,
            clustered=True,
            missing_rate=0.15,
            seed=19,
        )
    )
    return survey, truth, fit_thresholds(survey)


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
        clustered=True,
        seed=33,
    )
    truth = draw_parameters(config)
    rng = np.random.default_rng(33)
    errors, variances = [], []

    for _ in range(300):
        sample = simulate_responses(truth, config, rng)
        survey = duplicate_within_psu(sample)
        fit = fit_thresholds(survey)
        sampling = sampling_covariance(
            survey, fit, annual_clusters(cluster_membership(survey))
        )
        scales = sampling.index.join(
            fit.scales, on=["year", "item"], validate="1:1", maintain_order="left"
        )["s"]
        errors.append(scales.to_numpy() - truth.s[1:].ravel())
        variances.append(sampling.covariance)

    return np.stack(errors), np.stack(variances)

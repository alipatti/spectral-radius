from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtr

from polarization.data.margins import univariate_margins
from polarization.data.simulated import SimulationConfig, draw_parameters, simulate


@pytest.fixture(scope="module")
def config() -> SimulationConfig:
    return SimulationConfig(
        years=(1990, 1991, 1994),
        items={"c": 4, "a": 2, "b": 3},
        respondents_per_year=12000,
        delta_bar=0.03,
        omega=0.1,
        psi=0.07,
        seed=17,
    )


def test_parameter_normalization(config: SimulationConfig) -> None:
    """Fix Base-Year Means and Log Scales at Zero."""
    truth = draw_parameters(config)
    assert np.all(truth.mu[0] == 0)
    assert np.all(truth.s[0] == 0)


def test_true_correlations(config: SimulationConfig) -> None:
    """Generate Valid Drifting Correlation Matrices."""
    R = draw_parameters(config).R
    assert np.allclose(R, R.transpose(0, 2, 1))
    assert np.all(np.diagonal(R, axis1=1, axis2=2) == 1)
    assert np.all(np.linalg.eigvalsh(R) > 0)
    assert not np.array_equal(R[0], R[1])


def test_walk_uses_elapsed_years(config: SimulationConfig) -> None:
    """Recover the Gap-Scaled Drift Exactly at Zero Dispersion."""
    truth = draw_parameters(replace(config, omega=0, psi=0))
    elapsed = np.subtract(truth.years, truth.years[0])[:, None]
    assert np.allclose(truth.s, elapsed * config.delta_bar)


@pytest.mark.slow
def test_simulated_probabilities(config: SimulationConfig) -> None:
    """Match Each Year's Ordered Probit Margins."""
    survey, truth = simulate(config)
    counts = univariate_margins(survey)

    for t, year in enumerate(truth.years):
        for j, item in enumerate(truth.items):
            cells = counts.filter(year=year, item=item).sort("response")
            z = (truth.tau[item] - truth.mu[t, j]) / np.exp(truth.s[t, j] / 2)
            p = np.diff(np.r_[0, ndtr(z), 1])
            n = config.sample_sizes[t]
            assert np.all(
                np.abs(cells["n"].to_numpy() / n - p) < 5 * np.sqrt(p * (1 - p) / n)
            )


def test_simulated_design(config: SimulationConfig) -> None:
    """Assign Repeated PSU Labels and Unequal Weights Under Clustering."""
    survey, _ = simulate(
        replace(config, respondents_per_year=(40, 60, 80), clustered=True)
    )
    people = survey.respondents
    assert people["psu"].null_count() == 0
    assert people.filter(year=1990)["psu"].n_unique() == 2
    assert people["weight"].n_unique() > 1


def test_missing_answers_keep_fielded_items(config: SimulationConfig) -> None:
    """Preserve the Fielding and Respondent Rosters Under Complete Missingness."""
    survey, _ = simulate(replace(config, respondents_per_year=10, missing_rate=1))
    assert survey.respondents.height == 30
    assert survey.items.height == 9
    assert survey.responses.is_empty()


@pytest.mark.slow
def test_standardized_walk_innovations(config: SimulationConfig) -> None:
    """Recover Independent Unit Innovations From the True Departure-Year Kernel."""
    config = replace(config, years=tuple(range(1900, 2400, 2)), omega=0.03)
    truth = draw_parameters(config)
    h = np.diff(truth.years)
    centered = np.diff(truth.s, axis=0) - h[:, None] * truth.delta[:, None]
    residual = centered / (config.omega * np.sqrt(h[:, None]))
    kernel = np.linalg.cholesky(truth.R[:-1] ** 2)
    whitened = np.linalg.solve(kernel, residual[:, :, None]).squeeze(-1)
    common = (truth.delta - truth.delta_bar) * np.sqrt(h) / truth.psi
    innovations = np.column_stack([whitened, common])
    assert np.max(np.abs(innovations.mean(axis=0))) < 0.22
    assert np.allclose(np.cov(innovations.T), np.eye(innovations.shape[1]), atol=0.30)

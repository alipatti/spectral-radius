import jax
import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import log_ndtr, ndtr

from polarization.data.margins import univariate_margins
from polarization.data.simulated import Truth
from polarization.data.survey import Survey
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.measurement import item_logp, item_objective
from polarization.estimators.thresholds import (
    ThresholdFit,
    _fit_item,
)


def test_upper_tail_log_mass() -> None:
    """Preserve the Log Mass Between Two Underflowing Normal Tails."""
    cuts = np.array([40.0, 40.2])
    left, right = log_ndtr(-cuts)
    expected = left + np.log1p(-np.exp(right - left))
    logp = np.asarray(jax.jit(item_logp)(cuts))
    assert logp[1] == pytest.approx(expected, rel=1e-12)


def test_gradient() -> None:
    """Differentiate the Weighted Log Likelihood Including Zero Cells."""
    theta = np.array([-0.7, -0.3, 0.2, 0.3, -0.1, -0.1, 0.4])
    counts = np.array(
        [[12.0, 19.0, 31.0, 17.0], [0.0, 21.5, 28.0, 32.0], [9.0, 23.0, 29.0, 12.0]]
    )
    _, grad = item_objective(theta, counts, counts.shape[1] - 1)
    numeric = approx_fprime(
        theta, lambda x: item_objective(x, counts, counts.shape[1] - 1)[0], 1e-7
    )
    assert np.allclose(grad, numeric, atol=2e-5)


@pytest.mark.slow
def test_recover_tau(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Recover Base-Year Cutpoints."""
    _, truth, fit = recovery

    for (item,), group in fit.tau.partition_by("item", as_dict=True).items():
        assert np.allclose(group["tau"], truth.tau[item], atol=0.045)


@pytest.mark.slow
@pytest.mark.parametrize("parameter", ["mu", "sigma"])
def test_recover_location_scale(
    recovery: tuple[Survey, Truth, ThresholdFit], parameter: str
) -> None:
    """Recover Each Identified Location or Standard Deviation."""
    _, truth, fit = recovery
    observed = fit.scales["mu" if parameter == "mu" else "s"].to_numpy().reshape(3, 2)
    expected = truth.mu[:, 1:] if parameter == "mu" else np.exp(truth.s[:, 1:] / 2)

    if parameter == "sigma":
        observed = np.exp(observed / 2)

    assert np.allclose(observed, expected, atol=0.045)


def test_invariance_effective_dimensions() -> None:
    """Exclude Empty Years and Globally Empty Categories From Restrictions."""
    counts = np.array([[3, 0, 6, 4, 7], [0, 0, 0, 0, 0], [8, 0, 5, 9, 2]])
    _, _, _, df = _fit_item(counts)
    assert df == 1


def test_empty_category() -> None:
    """Pool an Empty Intermediate Category Across Years Under Invariance."""
    counts = np.array([[15.0, 18.0, 12.0, 10.0], [21.0, 0.0, 14.0, 13.0]])
    a, mu, s, _ = _fit_item(counts)
    assert np.all(np.diff(a, axis=1) > 0)
    assert np.allclose(a, (a[0] - mu[:, None]) * np.exp(-s[:, None] / 2))


def test_boundary_year() -> None:
    """Retain Empirical Cuts and Surface an Unidentified Ternary Scale."""
    a, _, s, _ = _fit_item(np.array([[10.0, 20.0, 10.0], [20.0, 0.0, 20.0]]))
    assert np.array_equal(a[1], [0.0, 0.0])
    assert np.isnan(s[1])


def test_invariance_deviance(simulated_survey: Survey, first_stage: FirstStage) -> None:
    """Compare the Restricted and Saturated Weighted Log Likelihoods."""
    fit = first_stage.thresholds

    n = (
        univariate_margins(simulated_survey)
        .filter(item="b")
        .sort("year", "response")["weight"]
        .to_numpy()
        .reshape(4, 4)
    )
    a = fit.standardized.filter(item="b")["a"].to_numpy().reshape(4, 3)
    probabilities = np.diff(
        np.pad(ndtr(a), ((0, 0), (1, 1)), constant_values=(0, 1)), axis=1
    )
    expected = (
        2 * (n * np.log((n / n.sum(axis=1, keepdims=True)) / probabilities)).sum()
    )
    assert fit.invariance.select("deviance", "df").row(0) == pytest.approx(
        (expected, 3)
    )

import jax
import numpy as np
import polars as pl
import pytest
from scipy.optimize import approx_fprime
from scipy.special import log_ndtr, ndtr

from polarization.data.margins import univariate_margins
from polarization.data.simulated import Truth
from polarization.data.survey import Survey
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.measurement import (
    MIN_CUTS,
    MIN_YEARS,
    item_derivatives,
    item_logp,
    item_objective,
    item_system,
    pad_to,
)
from polarization.estimators.thresholds import (
    ThresholdFit,
    _fit_item,
)


@jax.enable_x64()
def test_upper_tail_log_mass() -> None:
    """Preserve the Log Mass Between Two Underflowing Normal Tails."""
    cuts = np.array([40.0, 40.2])
    left, right = log_ndtr(-cuts)
    expected = left + np.log1p(-np.exp(right - left))
    logp = np.asarray(jax.jit(item_logp)(pad_to(cuts, (MIN_CUTS,), np.inf)))
    assert logp[1] == pytest.approx(expected, rel=1e-12)


def test_gradient() -> None:
    """Differentiate the Weighted Log Likelihood Including Zero Cells."""
    theta = np.array([-0.7, -0.3, 0.2, 0.3, -0.1, -0.1, 0.4])
    counts = np.array(
        [[12.0, 19.0, 31.0, 17.0], [0.0, 21.5, 28.0, 32.0], [9.0, 23.0, 29.0, 12.0]]
    )

    def evaluate(x: np.ndarray) -> tuple[float, np.ndarray]:
        point = np.r_[
            x[:3], np.zeros(MIN_CUTS - 3), x[3:], np.zeros(2 * (MIN_YEARS - 3))
        ]
        value, grad = item_objective(
            point, pad_to(counts, (MIN_YEARS, MIN_CUTS + 1)), 3
        )
        return float(value), np.asarray(grad)[np.r_[:3, MIN_CUTS : MIN_CUTS + 4]]

    _, grad = evaluate(theta)
    numeric = approx_fprime(theta, lambda x: evaluate(x)[0], 1e-7)
    assert np.allclose(grad, numeric, atol=2e-5)


@pytest.mark.slow
def test_recover_tau(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Recover Base-Year Cutpoints."""
    _, truth, fit = recovery

    for (item,), group in (
        fit.standardized.filter(pl.col("year") == pl.col("year").min())
        .partition_by("item", as_dict=True)
        .items()
    ):
        assert np.allclose(group["a"], truth.tau[item], atol=0.045)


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
    df = _fit_item(counts, np.arange(len(counts))).df
    assert df == 1


def test_empty_category() -> None:
    """Pool an Empty Intermediate Category Across Years Under Invariance."""
    counts = np.array([[15.0, 18.0, 12.0, 10.0], [21.0, 0.0, 14.0, 13.0]])
    fit = _fit_item(counts, np.arange(len(counts)))
    a = fit.a
    mu, s = fit.anchored_parameters().T
    assert np.all(np.diff(a, axis=1) > 0)
    assert np.allclose(a, (a[0] - mu[:, None]) * np.exp(-s[:, None] / 2))


def test_boundary_year() -> None:
    """Retain Empirical Cuts and Surface an Unidentified Ternary Scale."""
    fit = _fit_item(np.array([[10.0, 20.0, 10.0], [20.0, 0.0, 20.0]]), np.arange(2))
    a = fit.a
    _, s = fit.anchored_parameters().T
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


def test_narrow_interval() -> None:
    """Keep the Local Normal Density and Empty-Category Hessian Finite."""
    cuts = pad_to(np.array([0.0, 1e-17]), (MIN_CUTS,), np.inf)
    logp = jax.jit(item_logp)(cuts.astype(np.float32), 1.0, 0.0)
    assert logp.dtype == np.float64
    assert float(logp[1]) == pytest.approx(np.log(1e-17 / np.sqrt(2 * np.pi)) - 0.5)
    _, hessian, _ = item_derivatives(
        np.r_[cuts, 0.0, 0.0], pad_to(np.array([20.0, 0.0, 20.0]), (MIN_CUTS + 1,))
    )
    assert np.isfinite(hessian).all()


def test_refined_scale_covariance() -> None:
    """Recover the Sandwich at a Tight Independent Root of the Item Score."""
    counts = np.array(
        [
            [468.8499036266755, 658.5212079485087, 637.832845978113, 379.7630651070593],
            [
                595.8440208212986,
                614.1238110953838,
                593.2677076859771,
                362.57080951102364,
            ],
            [
                474.31845010319995,
                582.5657389271065,
                640.5425974284628,
                434.63848723655303,
            ],
        ]
    )
    fit = _fit_item(counts, np.arange(len(counts)))
    a = fit.a
    mu, s = fit.anchored_parameters().T
    scores, information, _ = item_system(a[0], mu, s, counts)
    influence = np.linalg.solve(information, scores.reshape(12, -1).T).T[:, 4::2]
    covariance = influence.T @ (counts.reshape(-1, 1) * influence)
    # independent probit score root with a complex-step observed hessian
    expected = [
        [0.004192010535083142, 0.002002593477926879],
        [0.002002593477926879, 0.004146637972616045],
    ]
    np.testing.assert_allclose(covariance, expected, rtol=1e-10, atol=0)

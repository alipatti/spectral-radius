import numpy as np
import polars as pl
import pytest
from scipy.optimize import approx_fprime
from scipy.stats import multivariate_normal

from polarization.data.margins import pairwise_margins, univariate_margins
from polarization.data.simulated import SimulationConfig, Truth, simulate
from polarization.data.survey import Survey
from polarization.estimators.correlations import (
    _fit_batch,
    _Rectangles,
    correlation_array,
    fit_correlations,
)
from polarization.estimators.sampling import sampling_covariance
from polarization.estimators.thresholds import (
    ThresholdFit,
    _fit_item,
    _objective,
    _probabilities,
    fit_thresholds,
)


def test_gradient() -> None:
    """Differentiate the Weighted Log Likelihood Including Zero Cells."""
    theta = np.array([-0.7, -0.3, 0.2, 0.3, -0.1, -0.1, 0.4])
    counts = np.array(
        [[12.0, 19.0, 31.0, 17.0], [0.0, 21.5, 28.0, 32.0], [9.0, 23.0, 29.0, 12.0]]
    )
    _, grad = _objective(theta, counts)
    numeric = approx_fprime(theta, lambda x: _objective(x, counts)[0], 1e-7)
    assert np.allclose(grad, numeric, atol=2e-5)


@pytest.mark.parametrize("rho", [-0.999, -0.98, -0.45, 0.0, 0.37, 0.97, 0.999])
def test_rectangle_probabilities(rho: float) -> None:
    """Match SciPy Rectangle Probabilities Across Finite and Infinite Edges."""
    a, b = np.array([-0.8, 0.4]), np.array([-0.7999, 0.1, 0.8])
    p = _Rectangles(a[None, :], b[None, :]).evaluate(np.array([rho]))
    x, y = np.r_[-np.inf, a, np.inf], np.r_[-np.inf, b, np.inf]
    lower = np.stack(np.meshgrid(x[:-1], y[:-1], indexing="ij"), axis=-1)
    upper = np.stack(np.meshgrid(x[1:], y[1:], indexing="ij"), axis=-1)
    expected = multivariate_normal.cdf(
        upper,
        cov=[[1, rho], [rho, 1]],
        lower_limit=lower,
        abseps=1e-8,
        rng=np.random.default_rng(11),
    )
    assert np.allclose(p[0], expected, atol=2e-6)


@pytest.fixture(scope="module")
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


def test_recover_tau(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Recover Base-Year Cutpoints."""
    _, truth, fit = recovery

    for (item,), group in fit.tau.partition_by("item", as_dict=True).items():
        assert np.allclose(group["tau"], truth.tau[item], atol=0.045)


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


def test_recover_correlations(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Recover Polychoric Correlations With Arbitrary Item Order."""
    survey, truth, fit = recovery
    frame = fit_correlations(pairwise_margins(survey), fit)
    assert np.allclose(
        correlation_array(frame, truth.items[::-1]), truth.R[:, ::-1, ::-1], atol=0.04
    )


def test_missing_pair(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Keep a Null Estimate for an Unobserved Pair."""
    survey, _, fit = recovery
    margins = pairwise_margins(survey).filter(
        ~((pl.col("year") == 3) & (pl.col("item_b") == "c"))
    )
    frame = fit_correlations(margins, fit)
    assert frame["rho"].null_count() == 2
    assert np.isnan(correlation_array(frame, ["c", "a"])[1, 0, 1])


def test_empty_category() -> None:
    """Pool an Empty Intermediate Category Across Years Under Invariance."""
    counts = np.array([[15.0, 18.0, 12.0, 10.0], [21.0, 0.0, 14.0, 13.0]])
    a, mu, s = _fit_item(counts)
    assert np.all(np.diff(a, axis=1) > 0)
    assert np.allclose(a, (a[0] - mu[:, None]) * np.exp(-s[:, None] / 2))


def test_boundary_year() -> None:
    """Retain Empirical Cuts and Surface an Unidentified Ternary Scale."""
    a, _, s = _fit_item(np.array([[10.0, 20.0, 10.0], [20.0, 0.0, 20.0]]))
    assert np.array_equal(a[1], [0.0, 0.0])
    assert np.isnan(s[1])


def test_invariance_lr(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Compare the Restricted and Saturated Weighted Log Likelihoods."""
    survey, _, fit = recovery

    n = (
        univariate_margins(survey)
        .filter(item="c")
        .sort("year", "response")["weight"]
        .to_numpy()
        .reshape(3, 5)
    )
    a = fit.standardized.filter(item="c")["a"].to_numpy().reshape(3, 4)
    expected = (
        2 * (n * np.log((n / n.sum(axis=1, keepdims=True)) / _probabilities(a))).sum()
    )
    assert fit.invariance.select("lr", "df").row(0) == pytest.approx((expected, 4))


@pytest.fixture(scope="module")
def monte_carlo() -> tuple[np.ndarray, np.ndarray]:
    """Partition Independent Cross-Sections Into Replicates With Common Truth."""
    n = 1200
    source, truth = simulate(
        SimulationConfig(
            (1, 2, 4),
            {"a": 3, "b": 4},
            300 * n,
            missing_rate=0.1,
            clustered=True,
            seed=33,
        )
    )
    replicate = (pl.col("respondent_id") // n).alias("replicate")
    roster = source.respondents.with_columns(
        replicate, psu=(pl.col("respondent_id") // 10).cast(pl.String)
    )
    people = roster.partition_by("replicate", as_dict=True, include_key=False)
    answers = source.responses.with_columns(replicate).partition_by(
        "replicate", as_dict=True, include_key=False
    )
    errors, variances = [], []

    def twins(frame: pl.DataFrame) -> pl.DataFrame:
        # two identical respondents per household induce within-psu dependence
        return pl.concat([frame, frame.with_columns(pl.col("respondent_id") + 300 * n)])

    for key, respondents in people.items():
        survey = Survey(twins(respondents), source.items, twins(answers[key]))
        fit = fit_thresholds(survey)
        sampling = sampling_covariance(survey, fit)
        scales = sampling.index.join(fit.scales, on=["year", "item"], validate="1:1")[
            "s"
        ]
        errors.append(scales.to_numpy() - truth.s[1:].ravel())
        variances.append(sampling.covariance)

    return np.stack(errors), np.stack(variances)


@pytest.mark.slow
def test_sampling_covariance(monte_carlo: tuple[np.ndarray, np.ndarray]) -> None:
    """Recover the Joint Monte Carlo Covariance Including Shared Base-Year Noise."""
    errors, variances = monte_carlo
    empirical = np.cov(errors.T)
    expected = variances.mean(axis=0)
    mc_se = np.sqrt(
        (np.outer(expected.diagonal(), expected.diagonal()) + expected**2)
        / (len(errors) - 1)
    )
    assert np.all(abs(empirical - expected) < 3.5 * mc_se)


@pytest.mark.slow
def test_sampling_coverage(monte_carlo: tuple[np.ndarray, np.ndarray]) -> None:
    """Cover True Log Scales at the Nominal Gaussian Rate."""
    errors, variances = monte_carlo
    z = errors / np.sqrt(variances.diagonal(axis1=1, axis2=2))
    assert np.all(abs((abs(z) < 1.96).mean(axis=0) - 0.95) < 0.045)


def test_boundary_correlation() -> None:
    """Fit a Perfectly Concordant Binary Pair at the Endpoint."""
    cuts = np.zeros((1, 1))
    counts = np.array([[[12.0, 0.0], [0.0, 12.0]]])
    assert _fit_batch(counts, cuts, cuts)[0] == 1


def test_uninformative_correlation() -> None:
    """Mark a Constant Item's Correlation as Unidentified."""
    counts = np.array([[[12.0, 17.0], [0.0, 0.0]]])
    assert np.isnan(_fit_batch(counts, np.array([[np.inf]]), np.array([[0.2]]))[0])

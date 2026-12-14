import jax
import numpy as np
import polars as pl
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.special import ndtr
from scipy.stats import multivariate_normal

from polarization.data.margins import pairwise_margins
from polarization.data.simulated import Truth
from polarization.data.survey import Survey
from polarization.estimators.correlations import (
    _fit_batch,
    correlation_array,
    fit_correlations,
)
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.measurement import pair_influences, pair_logp
from polarization.estimators.thresholds import ThresholdFit

_logp = jax.jit(pair_logp)


def _masses(a: np.ndarray, b: np.ndarray, rho: np.ndarray) -> np.ndarray:
    return np.exp(_logp(rho, a, b))


@pytest.mark.parametrize("rho", [-0.999, -0.98, -0.45, 0.0, 0.37, 0.97, 0.999])
def test_rectangle_probabilities(rho: float) -> None:
    """Match SciPy Rectangle Probabilities Across Finite and Infinite Edges."""
    a, b = np.array([-0.8, 0.4]), np.array([-0.7999, 0.1, 0.8])
    p = _masses(a[None, :], b[None, :], np.array([rho]))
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


@pytest.mark.slow
def test_recover_correlations(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Recover Polychoric Correlations With Arbitrary Item Order."""
    survey, truth, fit = recovery
    frame = fit_correlations(pairwise_margins(survey), fit)
    assert np.allclose(
        correlation_array(
            frame.select("n", "rho", "item_b", "year", "item_a"), truth.items[::-1]
        ),
        truth.R[:, ::-1, ::-1],
        atol=0.04,
    )


def test_missing_pair(simulated_survey: Survey, first_stage: FirstStage) -> None:
    """Keep a Null Estimate for an Unobserved Pair."""
    margins = pairwise_margins(simulated_survey).filter(
        ~((pl.col("year") == 2002) & (pl.col("item_b") == "c"))
    )
    frame = fit_correlations(margins, first_stage.thresholds)
    assert frame["rho"].null_count() == 2
    assert frame.filter(pl.col("rho").is_null())["n"].to_list() == [0, 0]
    assert np.isnan(correlation_array(frame, ["c", "a"])[1, 0, 1])


@pytest.mark.parametrize(
    ("rho", "expected"), [(0.95, -88.0701939021), (0.9999, -40017.38626808)]
)
def test_discordant_tail_mass(rho: float, expected: float) -> None:
    """Resolve Discordant Log Masses Even When the Probability Underflows."""
    cut = np.array([[2.0]])
    actual = _logp(np.array([rho]), cut, -cut)
    assert float(actual[0, 1, 0]) == pytest.approx(expected, abs=2e-7, rel=0)


@pytest.mark.parametrize(
    ("a", "b", "counts"),
    [
        (
            [-1.23220771, 0.19778079],
            [0.64091045, 1.03685742],
            [[0, 0, 1], [0, 0, 0], [0, 50, 39]],
        ),
        (
            [-0.05995355, 0.08763860],
            [0.25110141, 1.21270059],
            [[0, 0, 0], [45, 17, 0], [0, 0, 0]],
        ),
        # tripling the weights makes the lower grid peak win after refinement
        (
            [-0.05995355, 0.08763860],
            [0.25110141, 1.21270059],
            [[0, 0, 0], [135, 51, 0], [0, 0, 0]],
        ),
    ],
)
def test_sparse_polychoric_mode(
    a: list[float], b: list[float], counts: list[list[int]]
) -> None:
    """Match the Global Penalized Mode From Conditional-Normal Integration."""
    table = np.array(counts)
    x = np.r_[-np.inf, a, np.inf]
    y = np.r_[-np.inf, b, np.inf]

    def objective(rho: float) -> float:
        sd = np.sqrt(1 - rho**2)
        score = np.log1p(-(rho**2))

        def integrand(z: float, j: int) -> float:
            lo, hi = (y[j : j + 2] - rho * z) / sd

            if lo > 0:
                lo, hi = -hi, -lo

            return np.exp(-(z**2) / 2) * (ndtr(hi) - ndtr(lo)) / np.sqrt(2 * np.pi)

        for i, j in zip(*np.nonzero(table), strict=True):
            mass = quad(
                integrand, x[i], x[i + 1], args=(j,), epsabs=1e-80, epsrel=1e-10
            )[0]

            if mass == 0:
                return np.inf

            score += table[i, j] * np.log(mass)

        return -score

    grid = np.linspace(-0.9999, 0.9999, 101)
    values = np.array([objective(r) for r in grid])
    minima = 1 + np.flatnonzero(
        (values[1:-1] < values[:-2]) & (values[1:-1] < values[2:])
    )
    modes = [
        minimize_scalar(objective, bounds=(grid[k - 1], grid[k + 1]), method="bounded")
        for k in minima
    ]
    expected = min(modes, key=lambda mode: mode.fun).x
    rho = _fit_batch(table[None], np.array([a]), np.array([b]))[0]
    assert rho == pytest.approx(expected, abs=3e-6)


def test_uninformative_correlation() -> None:
    """Mark a Constant Item's Correlation as Unidentified."""
    counts = np.array([[[12.0, 17.0], [0.0, 0.0]]])
    assert np.isnan(_fit_batch(counts, np.array([[np.inf]]), np.array([[0.2]]))[0])


def test_binary_cell_influences() -> None:
    """Include the Correlation Prior Only in the Observed Information."""
    counts = np.array([[[10.0, 20.0], [15.0, 25.0]]])
    rho = np.array([0.75])
    signs = np.array([[1.0, -1.0], [-1.0, 1.0]])
    masses = 0.25 + signs * np.arcsin(rho[0]) / (2 * np.pi)
    score = signs / (2 * np.pi * np.sqrt(1 - rho[0] ** 2) * masses)
    curvature = score**2 - rho[0] / (1 - rho[0] ** 2) * score
    information = (counts * curvature).sum() + 2 * (1 + rho[0] ** 2) / (
        1 - rho[0] ** 2
    ) ** 2
    cut = np.zeros((1, 1))
    assert np.allclose(
        pair_influences(rho, cut, cut, counts)[0],
        score / information,
    )


def test_quadrature_switch_influences() -> None:
    """Recover Binary Cell Influences at the Quadrature Switch."""
    counts = np.array([[[689.3212, 0.5201], [121.8278, 246.3099]]])
    a, b = np.array([[0.1]]), np.array([[0.5]])
    rho = _fit_batch(counts, a, b)
    # conditional-normal integration and the analytic binary score at 0.97999866
    expected = [[9.83900935e-6, -8.16001001e-3], [-3.48358905e-5, 1.72302415e-5]]
    assert rho[0] == pytest.approx(0.97999866, abs=1e-7)
    np.testing.assert_allclose(
        pair_influences(rho, a, b, counts)[0], expected, rtol=1e-5
    )


def test_underflow_cell_influence() -> None:
    """Recover a Score Contribution When the Occupied Cell Mass Underflows."""
    counts = np.array([[[0.0, 0.0], [1.0, 0.0]]])
    cut = np.array([[2.0]])
    influence = pair_influences(np.array([0.995]), cut, -cut, counts)
    # conditional-normal integration scaled by the finite corner density
    assert influence[0, 1, 0] == pytest.approx(-0.00250077810528, rel=1e-7)

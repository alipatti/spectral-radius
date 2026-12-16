"""Check the Gaussian Copula With Pair- and Year-Specific Free Thresholds."""

from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from jax import Array
from scipy.special import ndtri, rel_entr
from scipy.stats import chi2

from polarization.data.design import prepare_years
from polarization.data.survey import Survey
from polarization.estimators.measurement import MIN_CUTS, pad_to, pair_logp

# a 3 x 3 table leaves 3 degrees of freedom after both items' cuts and the
# correlation. a binary item against c categories leaves c - 2, and binary
# items have no scale to identify, so they are left out
MIN_CATEGORIES = 3

# misfit per degree of freedom, which unlike the statistic does not grow with n
RMSEA = (
    (pl.col("statistic") - pl.col("df")).clip(lower_bound=0)
    / (pl.col("df") * pl.col("n_eff"))
).sqrt()


@jax.jit
def _probabilities(a: Array, b: Array, rho: Array) -> Array:
    return jnp.exp(pair_logp(rho[None], a[None], b[None], True)[0])


_jacobian = jax.jit(jax.jacfwd(_probabilities, argnums=(0, 1, 2)))


def _fit(observed: np.ndarray) -> np.ndarray:
    # start at independence and fit both sets of cuts and rho by fisher scoring
    na, nb = np.array(observed.shape) - 1
    theta = np.r_[
        ndtri(observed.sum(1).cumsum()[:-1]), ndtri(observed.sum(0).cumsum()[:-1]), 0.0
    ]

    def unpack(point: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        return point[:na], point[na : na + nb], float(point[-1])

    width = max(na, nb, MIN_CUTS)

    def inputs(point: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        a, b, rho = unpack(point)
        return pad_to(a, (width,), np.inf), pad_to(b, (width,), np.inf), rho

    def probabilities(point: np.ndarray) -> np.ndarray:
        return np.asarray(_probabilities(*inputs(point)))[: na + 1, : nb + 1]

    p = probabilities(theta)
    for _ in range(60):
        left, right, corr = _jacobian(*inputs(theta))
        jac = np.dstack(
            (np.asarray(left)[:, :, :na], np.asarray(right)[:, :, :nb], corr)
        )[: na + 1, : nb + 1]
        positive = p > 0
        root = np.sqrt(p[positive])
        direction = np.linalg.lstsq(
            jac[positive] / root[:, None],
            (observed[positive] - p[positive]) / root,
            rcond=None,
        )[0]
        if np.max(np.abs(direction)) < 1e-7:
            return p

        loss = rel_entr(observed, p).sum()
        for _ in range(40):
            trial = theta + direction
            a, b, rho = unpack(trial)
            if abs(rho) < 1 and (np.diff(a) > 0).all() and (np.diff(b) > 0).all():
                candidate = probabilities(trial)
                if rel_entr(observed, candidate).sum() <= loss + 1e-15:
                    theta, p = trial, candidate
                    break
            direction *= 0.5
        else:
            raise RuntimeError("Copula Likelihood Line Search Failed")
    raise RuntimeError("Copula Likelihood Did Not Converge")


def copula_checks(survey: Survey) -> pl.DataFrame:
    """Test Pair-Year Gaussian Copulas With Unrestricted Margins."""
    rows = []
    for design in prepare_years(survey):
        for left, right in combinations(
            np.flatnonzero(design.categories >= MIN_CATEGORIES), 2
        ):
            x, y = design.answers[[left, right]]
            joint = (x >= 0) & (y >= 0)
            a, i = np.unique(x[joint], return_inverse=True)
            b, j = np.unique(y[joint], return_inverse=True)
            if min(len(a), len(b)) < MIN_CATEGORIES:
                continue

            shape = len(a), len(b)
            cells = len(b) * i + j
            indicators = np.zeros((len(joint), len(a) * len(b)))
            indicators[np.flatnonzero(joint), cells] = 1
            counts = design.weights @ indicators
            observed = counts / counts.sum()
            residual = indicators - joint[:, None] * observed
            scores = design.cluster_totals(residual) / counts.sum()
            # match the multinomial covariance trace to its stratified sandwich
            n_eff = (1 - observed @ observed) / np.square(scores).sum()
            table = observed.reshape(shape)
            p = _fit(table)
            df = len(a) * len(b) - len(a) - len(b)
            statistic = 2 * n_eff * rel_entr(table, p).sum()
            rows.append(
                (
                    design.year,
                    design.items[left],
                    design.items[right],
                    n_eff,
                    statistic,
                    df,
                    chi2.sf(statistic, df),
                )
            )
    return pl.DataFrame(
        rows,
        schema={
            "year": pl.Int64,
            "item_a": pl.String,
            "item_b": pl.String,
            "n_eff": pl.Float64,
            "statistic": pl.Float64,
            "df": pl.Int64,
            "p_value": pl.Float64,
        },
        orient="row",
    ).with_columns(RMSEA.alias("rmsea"))

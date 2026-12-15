"""Correct Plug-In Functionals for First-Stage Bias and Draw Their Sampling Error.

Every first-stage estimate carries influence functions summed to the year's
survey clusters, followed by rows that summarize other years' threshold
influence. Estimates from one year share these rows, so one vector of Gaussian
multipliers perturbs all of them together, as a design-based multiplier
bootstrap (Kline and Santos 2012).

A functional f evaluated at noisy estimates is biased, as a squared correlation
overstates its square. Two estimates of the bias b share the rest of the code:

- "bootstrap" (the default): b is the mean of f at the multiplier draws less f
  at the estimates (Efron and Tibshirani 1993, ch. 10).
- "jackknife": b is the grouped jackknife estimate sum_r c_r (f_r - f) from
  refits that each delete one random group of clusters (Kott 2001).

Each draw is f at the draw's scales, less b, plus the draw's centered
multiplier noise. Both corrections average b over the posterior scale draws,
giving one shift per functional and year.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from polarization.data.design import jackknife_bias

type Correction = Literal["bootstrap", "jackknife"]
type Statistic = Callable[..., dict[str, np.ndarray]]

BATCH = 128


@dataclass(frozen=True)
class Estimate:
    """Hold a Plug-In Input, Its Cluster Influences, and Its Jackknife Refits."""

    value: np.ndarray
    influences: np.ndarray
    """Influence rows shaped (rows, value.size)."""
    replicates: np.ndarray
    """Refits shaped (replicates, *value.shape), with no rows under the bootstrap."""

    def perturb(self, multipliers: np.ndarray) -> np.ndarray:
        """Add Multiplier Draws of the Influences, Leading With the Draw Axis."""
        delta = multipliers @ self.influences
        return self.value + delta.reshape(len(multipliers), *self.value.shape)


def variance(influences: np.ndarray) -> np.ndarray:
    """Design-Based Sampling Variance of Each Entry."""
    return np.einsum("cp,cp->p", influences, influences)


@dataclass(frozen=True)
class Evaluation:
    """One Statistic's Plug-In Values, Multiplier Noise, and Bias by Scale Draw."""

    value: np.ndarray
    noise: np.ndarray
    bias: np.ndarray


def evaluate(
    statistic: Statistic,
    log_scales: np.ndarray,
    estimates: Sequence[Estimate],
    coefficients: np.ndarray | None,
    rng: np.random.Generator,
) -> dict[str, Evaluation]:
    """Evaluate a Plug-In Statistic at Each Scale Draw With Its Bias.

    `statistic` maps `(log_scales, *values)` to named arrays and broadcasts
    over leading axes. Jackknife `coefficients` give each draw the jackknife
    bias at its scales. Without them, the bootstrap bias at a draw is its
    multiplier noise, which only its mean over draws estimates. Any NaN
    evaluation raises, since dropping it would bias the correction.
    """
    rows = len(estimates[0].influences)
    values = tuple(estimate.value for estimate in estimates)
    parts: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    for start in range(0, len(log_scales), BATCH):
        chunk = log_scales[start : start + BATCH]
        multipliers = rng.standard_normal((len(chunk), rows))
        point = statistic(chunk, *values)
        noisy = statistic(chunk, *(e.perturb(multipliers) for e in estimates))

        if coefficients is not None:
            replicated = statistic(
                chunk[None], *(e.replicates[:, None] for e in estimates)
            )

        for name, value in point.items():
            value = np.broadcast_to(value, len(chunk))
            noise = noisy[name] - value
            bias = (
                noise
                if coefficients is None
                else jackknife_bias(
                    np.broadcast_to(replicated[name], (len(coefficients), len(chunk))),
                    value,
                    coefficients,
                )
            )
            parts.setdefault(name, []).append((value, noise, bias))

    results = {}

    for name, batches in parts.items():
        arrays = [np.concatenate(part) for part in zip(*batches, strict=True)]

        if missing := sum(int(np.isnan(x).sum()) for x in arrays):
            raise ValueError(f"{missing} Evaluations of {name!r} Are NaN")

        results[name] = Evaluation(*arrays)

    return results


def corrected_draws(
    statistic: Statistic,
    log_scales: np.ndarray,
    estimates: Sequence[Estimate],
    coefficients: np.ndarray | None,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """Draw a Bias-Corrected Plug-In Statistic at Each Posterior Scale Draw."""
    return {
        name: e.value + e.noise - e.noise.mean() - e.bias.mean()
        for name, e in evaluate(
            statistic, log_scales, estimates, coefficients, rng
        ).items()
    }

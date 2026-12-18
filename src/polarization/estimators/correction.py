"""Correct Plug-In Functionals for First-Stage Bias and Draw Their Sampling Error.

Every first-stage estimate carries influence functions summed to the year's
survey clusters, followed by rows that summarize other years' threshold
influence. Estimates from one year share these rows, so one vector of Gaussian
multipliers perturbs all of them together, as a design-based multiplier
bootstrap (Kline and Santos 2012).

A functional f evaluated at noisy estimates is biased, as a squared correlation
overstates its square. Four estimates of the bias b share the rest of the code:

- "iterated" (the default): the double bootstrap b = 3 (E* f* - f) - (E** f**
  - f), so that f - b = 3 f - 3 E* f* + E** f** (Hall and Martin 1988; Hall
  1992). With Gaussian multipliers and a fixed variance V, the
  second-level draw is the estimate plus Gaussian noise of variance 2 V, so
  E** f** is a draw with multipliers scaled by sqrt 2. This correction equals
  SIMEX with noise multiples 1 and 2 and a quadratic extrapolation to -1
  (Cook and Stefanski 1994), and it is exact for polynomials of degree 4.
- "bootstrap": the one-step b = E* f* - f (Efron and Tibshirani 1993, ch.
  10), exact only for quadratics. For f = d^4 at d = 0 it leaves -6 v^2.
- "jackknife": b is the grouped jackknife estimate sum_r c_r (f_r - f) from
  refits that each delete one random group of clusters (Kott 2001).
- "none": b = 0, the plug-in, as a comparison.

Each draw is f at the draw's scales, less b, plus the draw's centered
multiplier noise. Every correction averages b over the posterior scale draws,
giving one shift per functional and year.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from polarization.data.design import jackknife_bias

type Correction = Literal["iterated", "bootstrap", "jackknife", "none"]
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
    rng: np.random.Generator,
    correction: Correction = "iterated",
    coefficients: np.ndarray | None = None,
) -> dict[str, Evaluation]:
    """Evaluate a Plug-In Statistic at Each Scale Draw With Its Bias.

    `statistic` maps `(log_scales, *values)` to named arrays and broadcasts
    over leading axes. Its values may have trailing axes, such as a matrix. The jackknife's `coefficients` give each draw the
    jackknife bias at its scales. A bootstrap bias at a draw is built from its
    multiplier noise, which only its mean over draws estimates. The iterated
    correction's second-level draw reuses the first level's multipliers scaled
    by sqrt 2, which leaves its mean unchanged and cancels much of its Monte
    Carlo error. Any NaN evaluation raises, since dropping it would bias the
    correction.
    """
    rows = len(estimates[0].influences)
    values = tuple(estimate.value for estimate in estimates)
    parts: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    for start in range(0, len(log_scales), BATCH):
        chunk = log_scales[start : start + BATCH]
        multipliers = rng.standard_normal((len(chunk), rows))
        point = statistic(chunk, *values)
        noisy = statistic(chunk, *(e.perturb(multipliers) for e in estimates))

        if correction == "iterated":
            doubled = statistic(
                chunk, *(e.perturb(np.sqrt(2) * multipliers) for e in estimates)
            )

        if correction == "jackknife":
            replicated = statistic(
                chunk[None], *(e.replicates[:, None] for e in estimates)
            )

        for name, value in point.items():
            value = np.broadcast_to(value, noisy[name].shape)
            noise = noisy[name] - value

            match correction:
                case "iterated":
                    bias = 3 * noise - (doubled[name] - value)
                case "bootstrap":
                    bias = noise
                case "jackknife":
                    assert coefficients is not None
                    bias = jackknife_bias(
                        np.broadcast_to(
                            replicated[name], (len(coefficients), *value.shape)
                        ),
                        value,
                        coefficients,
                    )
                case "none":
                    bias = np.zeros_like(noise)

            parts.setdefault(name, []).append((value, noise, bias))

    results = {}

    for name, batches in parts.items():
        arrays = [np.concatenate(part) for part in zip(*batches, strict=True)]

        if missing := sum(int(np.isnan(x).sum()) for x in arrays):
            raise ValueError(f"{missing} Evaluations of {name!r} Are NaN")

        results[name] = Evaluation(*arrays)

    return results


def corrected(
    statistic: Statistic,
    estimates: Sequence[Estimate],
    rng: np.random.Generator,
    correction: Correction = "iterated",
    coefficients: np.ndarray | None = None,
    size: int = 4000,
) -> dict[str, np.ndarray]:
    """Correct a Plug-In Statistic That Does Not Depend on the Scales for Bias."""
    # avoid replicating a fixed matrix across all draws
    if len(estimates[0].influences) == 0:
        return statistic(*(estimate.value for estimate in estimates))

    evaluations = evaluate(
        lambda _, *values: statistic(*values),
        np.zeros((size, 0)),
        estimates,
        rng,
        correction,
        coefficients,
    )
    return {name: e.value[0] - e.bias.mean(axis=0) for name, e in evaluations.items()}


def corrected_draws(
    statistic: Statistic,
    log_scales: np.ndarray,
    estimates: Sequence[Estimate],
    rng: np.random.Generator,
    correction: Correction = "iterated",
    coefficients: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Draw a Bias-Corrected Plug-In Statistic at Each Posterior Scale Draw."""
    evaluations = evaluate(
        statistic, log_scales, estimates, rng, correction, coefficients
    )
    return {
        name: e.value + e.noise - e.noise.mean(axis=0) - e.bias.mean(axis=0)
        for name, e in evaluations.items()
    }

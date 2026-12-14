"""Refit the Headline Under Alternative Specs and Collect Comparable Draws.

Diagnostics ask whether an assumption holds. Checks here ask how much the
headline moves when it is relaxed. Each check builds a list of specs from a
baseline, and `run` fits them all with common random numbers.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import polars as pl

from polarization.data.survey import Survey
from polarization.diagnostics import rejected
from polarization.diagnostics.invariance import invariance_checks
from polarization.reporting import estimand_draws
from polarization.specification import Spec, fit, prepare


def run(
    survey: Survey,
    specs: Sequence[Spec],
    *,
    size: int = 4000,
    seed: int = 1988,
) -> pl.DataFrame:
    """Fit Every Spec With the Same Seed and Label Its Draws."""
    names = pl.Enum([spec.name for spec in specs])
    labels = pl.Enum([spec.label for spec in specs])
    frames = []

    for spec in specs:
        rng = np.random.default_rng(seed)
        draws = estimand_draws(fit(survey, spec, rng), rng, size)
        frames.append(
            draws.select(
                pl.lit(spec.name, names).alias("spec"),
                pl.lit(spec.label, labels).alias("label"),
                pl.all(),
            )
        )

    return pl.concat(frames)


def invariance_specs(survey: Survey, baseline: Spec) -> list[Spec]:
    """Free or Drop Items That Reject Threshold Invariance, at Widening Levels."""
    checks = invariance_checks(prepare(survey, baseline))

    def items(alpha: float, bonferroni: bool) -> tuple[str, ...]:
        return tuple(rejected(checks, alpha, bonferroni=bonferroni)["item"].sort())

    strict = items(0.05, True)
    specs = [
        baseline,
        replace(baseline, name="free", label="Free rejected", free=strict),
        replace(baseline, name="drop", label="Drop rejected", drop=strict),
        replace(
            baseline,
            name="free_p01",
            label="Free $p < 0.01$",
            free=items(0.01, False),
        ),
        replace(
            baseline,
            name="free_p05",
            label="Free $p < 0.05$",
            free=items(0.05, False),
        ),
    ]

    # widening levels can flag the same items, and an empty set is the baseline
    unique: dict[tuple[tuple[str, ...], tuple[str, ...]], Spec] = {}

    for spec in specs:
        unique.setdefault((spec.free, spec.drop), spec)

    return list(unique.values())

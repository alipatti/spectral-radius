"""Refit the Headline Under Alternative Specs and Collect Comparable Draws.

Diagnostics ask whether an assumption holds. Checks here ask how much the
headline moves when it is relaxed. Each check builds its alternative specs from
the baseline, which is fit once as the headline, and `run` fits them all with
common random numbers.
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
    panel = prepare(survey, baseline)
    checks = invariance_checks(panel)
    n_items = panel.items["item"].n_unique()

    def items(alpha: float, bonferroni: bool) -> tuple[str, ...]:
        return tuple(rejected(checks, alpha, bonferroni=bonferroni)["item"].sort())

    strict = items(0.05, True)
    specs = [
        replace(baseline, name="free", label="Free rejected", free=strict),
        replace(baseline, name="drop", label="Drop rejected", drop=strict),
        replace(
            baseline,
            name="free_p01",
            label="Free p < 0.01",
            free=items(0.01, False),
        ),
        replace(
            baseline,
            name="free_p05",
            label="Free p < 0.05",
            free=items(0.05, False),
        ),
    ]

    # widening levels can flag the same items, and an empty set is the baseline
    unique = {(baseline.free, baseline.drop): baseline}

    for spec in specs:
        # a correlation needs two items
        if n_items - len(spec.drop) >= 2:
            unique.setdefault((spec.free, spec.drop), spec)

    return list(unique.values())[1:]


def correction_specs(baseline: Spec) -> list[Spec]:
    """Swap the Iterated Bootstrap's Bias Estimate for the Grouped Jackknife's."""
    return [
        replace(baseline, name="jackknife", label="Jackknife", correction="jackknife")
    ]


def scale_specs(survey: Survey, baseline: Spec) -> list[Spec]:
    """Vary Which Items Identify Scale, and Drop the Items Whose Scale Is Imputed."""
    items = prepare(survey, baseline).items
    count = pl.col("n_categories")

    def names(condition: pl.Expr) -> tuple[str, ...]:
        return tuple(items.filter(condition)["item"].unique().sort())

    specs = []
    drop = names(pl.col("item").is_in(["homosex", "premarsx"]))

    if drop:
        specs.append(
            replace(
                baseline,
                name="drop_sex",
                label="Drop " + " and ".join(f"`{item}`" for item in drop),
                drop=baseline.drop + drop,
            )
        )

    three, more, binary = names(count == 3), names(count >= 4), names(count == 2)

    if three and more:
        specs.extend(
            [
                replace(
                    baseline,
                    name="three_only",
                    label="Scale from 3 categories",
                    free=baseline.free + more,
                ),
                replace(
                    baseline,
                    name="four_plus_only",
                    label="Scale from 4+ categories",
                    free=baseline.free + three,
                ),
            ]
        )

    if binary and (three or more):
        specs.append(
            replace(
                baseline,
                name="drop_binary",
                label="Drop binary items",
                drop=baseline.drop + binary,
            )
        )

    return specs


def link_specs(baseline: Spec) -> list[Spec]:
    """Compare Probit and Logit Margins Under the Same Gaussian Copula."""
    return [replace(baseline, name="logit", label="Logit margins", link="logit")]

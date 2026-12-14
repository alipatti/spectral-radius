"""Check Modeling Assumptions Against Survey Data.

Each check module exposes `<name>_checks(survey)`, which returns one row per
tested unit with its key columns plus `statistic`, `df`, and `p_value`.
"""

import polars as pl


def rejected(
    checks: pl.DataFrame,
    alpha: float = 0.05,
    *,
    bonferroni: bool = True,
) -> pl.DataFrame:
    """Keep Checks Rejected at a Nominal or Bonferroni Level."""
    cutoff = alpha / max(checks.height, 1) if bonferroni else alpha
    return checks.filter(pl.col("p_value") < cutoff)


def rejection_summary(checks: pl.DataFrame, alpha: float = 0.05) -> tuple[int, int]:
    """Count Tested Units and Bonferroni Rejections."""
    return checks.height, rejected(checks, alpha).height

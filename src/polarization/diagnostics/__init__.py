"""Check Modeling Assumptions Against Survey Data.

Each check module exposes `<name>_checks(survey)`, which returns one row per
tested unit with its key columns plus `statistic`, `df`, and `p_value`.
"""

import polars as pl


def rejection_summary(checks: pl.DataFrame, alpha: float = 0.05) -> tuple[int, int]:
    """Count Tested Units and Bonferroni Rejections."""
    tested = checks.height
    return tested, int((checks["p_value"] < alpha / tested).sum()) if tested else 0

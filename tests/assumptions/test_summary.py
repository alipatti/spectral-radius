import polars as pl

from polarization.diagnostics import rejection_summary


def test_bonferroni_rejections() -> None:
    """Count Only Probabilities Strictly Below the Familywise Cutoff."""
    checks = pl.DataFrame({"p_value": [0.005, 0.01, 0.015, 0.5, 1.0]})
    assert rejection_summary(checks, 0.05) == (5, 1)
    assert rejection_summary(checks.clear(), 0.05) == (0, 0)

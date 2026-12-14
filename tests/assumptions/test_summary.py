import polars as pl

from polarization.diagnostics import rejected, rejection_summary


def test_bonferroni_rejections() -> None:
    """Count Only Probabilities Strictly Below the Familywise Cutoff."""
    checks = pl.DataFrame({"p_value": [0.005, 0.01, 0.015, 0.5, 1.0]})
    assert rejection_summary(checks, 0.05) == (5, 1)
    assert rejection_summary(checks.clear(), 0.05) == (0, 0)


def test_nominal_rejections() -> None:
    """Keep Rows Below the Unadjusted Level When Bonferroni Is Off."""
    checks = pl.DataFrame(
        {"item": list("abcde"), "p_value": [0.005, 0.01, 0.04, 0.5, 1.0]}
    )
    assert rejected(checks, 0.05, bonferroni=False)["item"].to_list() == ["a", "b", "c"]
    assert rejected(checks, 0.05)["item"].to_list() == ["a"]

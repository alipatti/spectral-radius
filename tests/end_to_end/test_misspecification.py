"""Report How the Gaussian Fit Reads Growth When the Latent Has Two Camps.

Report only: these scenarios have no expected bands yet. Run with -s to see
the tables. Growth is scored at the last year, where drift accumulates, and
averaged over years.
"""

import polars as pl
import pytest
from recovery import GAUSSIAN_SCENARIOS, SCENARIOS, YEARS, recovery, summarize

pytestmark = pytest.mark.slow

CAMP_SCENARIOS = [name for name in SCENARIOS if name not in GAUSSIAN_SCENARIOS]
COLUMNS = (
    "scenario",
    "estimand",
    "target",
    "standardized_bias",
    "standardized_bias_se",
    "bias",
    "bias_se",
    "relative_bias",
    "relative_bias_se",
    "coverage",
)


def test_camp_recovery_report() -> None:
    """Summarize Bias in Growth Since the Base Year Against Truth and Pseudo-Truth."""
    estimands = recovery(CAMP_SCENARIOS)[0].filter(
        pl.col("estimand").str.ends_with("_growth")
    )
    tables = {
        "endpoint": summarize(estimands.filter(year=YEARS[-1])),
        "all years": summarize(estimands),
    }

    with pl.Config(tbl_rows=-1, tbl_cols=-1, float_precision=3, tbl_width_chars=200):
        for name, table in tables.items():
            print(name, table.select(COLUMNS), sep="\n")

    expected = {name: SCENARIOS[name].replications for name in CAMP_SCENARIOS}

    for table in tables.values():
        assert (
            dict(
                table.group_by("scenario").agg(pl.col("replications").min()).iter_rows()
            )
            == expected
        )
        assert table["bias"].is_finite().all()

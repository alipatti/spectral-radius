from collections.abc import Iterable
from pathlib import Path

import numpy as np
import plotnine as pn
import polars as pl
import pytest

from polarization.figures import (
    FACTORS,
    SHARES,
    TERMS,
    concentration,
    copula_misfit,
    decomposition,
    robustness,
    shares,
    survey_factors,
    total,
)


def _summary(estimands: Iterable[str]) -> pl.DataFrame:
    return pl.DataFrame(
        [(name, year, 0.0, 1.0, 2.0) for name in estimands for year in (2000, 2002)],
        schema=["estimand", "year", "p05", "p50", "p95"],
        orient="row",
    )


@pytest.mark.parametrize(
    "figure",
    [
        total(_summary(["squared_norm"])),
        decomposition(_summary(FACTORS), _summary(TERMS)),
        shares(_summary(SHARES)),
    ],
    ids=["total", "decomposition", "shares"],
)
def test_summary_figures_render(figure: pn.ggplot, tmp_path: Path) -> None:
    """Render Each Figure of Yearly Summaries."""
    figure.save(tmp_path / "figure.png", dpi=30, verbose=False)
    assert (tmp_path / "figure.png").stat().st_size


def test_single_year_concentration() -> None:
    """Show a Point When a Line Has Only One Year."""
    summary = _summary(["concentration"]).head(1)
    axis = concentration(summary).draw().axes[0]
    assert any(
        np.array_equal(layer.get_offsets(), [[1, 1]]) for layer in axis.collections
    )


def test_survey_factors() -> None:
    """Keep the Two Unidentified Panels in a Binary Survey's Row."""
    full = _summary(FACTORS)
    binary = full.with_columns(
        pl.col("year").cast(pl.Int32),
        pl.when(pl.col("estimand") == "concentration").then(
            pl.col("p05", "p50", "p95")
        ),
    )
    axes = survey_factors({"GSS": full, "House": binary, "Senate": binary}).draw().axes
    assert len(axes) == 9
    assert not any(ax.texts for ax in axes)
    assert [i for i, ax in enumerate(axes) if not ax.lines] == [3, 5, 6, 8]


def test_copula_misfit_renders(tmp_path: Path) -> None:
    """Render Pair-Year Misfit Points Over Their Yearly Median."""
    checks = pl.DataFrame(
        {"year": [2000, 2000, 2002, 2002], "rmsea": [0.0, 0.02, 0.01, 0.03]}
    )
    copula_misfit(checks).save(tmp_path / "figure.png", dpi=30, verbose=False)
    assert (tmp_path / "figure.png").stat().st_size


def test_robustness_renders(tmp_path: Path) -> None:
    """Render the Headline and Two Checks as Grouped Rows of Growth Intervals."""
    growth = _summary(["squared_norm", "trace"]).drop("year")
    checks = {
        "invariance": growth.with_columns(label=pl.lit("Free rejected")),
        "link": growth.with_columns(label=pl.lit("Logit margins")),
    }
    figure = robustness(growth, checks)
    figure.save(tmp_path / "figure.png", dpi=30, verbose=False)
    assert (tmp_path / "figure.png").stat().st_size

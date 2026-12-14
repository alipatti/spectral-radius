from collections.abc import Callable
from pathlib import Path

import plotnine as pn
import polars as pl
import pytest

from polarization.figures import HEADLINE, decomposition, growth_intervals, paths


@pytest.fixture
def summary() -> pl.DataFrame:
    """Give Two Specs, Two Years, and Every Headline Estimand."""
    labels = pl.Enum(["Baseline", "Changed"])
    return pl.DataFrame(
        [
            (label, estimand, year, 0.0 + shift, 1.0 + shift, 2.0 + shift)
            for label, shift in (("Baseline", 0.0), ("Changed", 0.5))
            for estimand in HEADLINE
            for year in (2000, 2002)
        ],
        schema=["label", "estimand", "year", "p05", "p50", "p95"],
        orient="row",
    ).with_columns(pl.col("label").cast(labels))


@pytest.mark.parametrize("plot", [paths, growth_intervals, decomposition])
def test_figures_render(
    summary: pl.DataFrame,
    plot: Callable[[pl.DataFrame], pn.ggplot],
    tmp_path: Path,
) -> None:
    """Render Each Figure From a Summary Frame."""
    plot(summary).save(tmp_path / "figure.png", dpi=30, verbose=False)
    assert (tmp_path / "figure.png").stat().st_size

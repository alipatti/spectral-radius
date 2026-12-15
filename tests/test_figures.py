from collections.abc import Callable, Iterable
from pathlib import Path

import plotnine as pn
import polars as pl
import pytest

from polarization.figures import (
    FACTORS,
    HEADLINE,
    SHARES,
    TERMS,
    between_within,
    decomposition,
    growth_intervals,
    paths,
    total,
)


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


@pytest.mark.parametrize("plot", [paths, growth_intervals])
def test_figures_render(
    summary: pl.DataFrame,
    plot: Callable[[pl.DataFrame], pn.ggplot],
    tmp_path: Path,
) -> None:
    """Render Each Figure From a Summary Frame."""
    plot(summary).save(tmp_path / "figure.png", dpi=30, verbose=False)
    assert (tmp_path / "figure.png").stat().st_size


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
        between_within(_summary(SHARES)),
    ],
    ids=["total", "decomposition", "between-within"],
)
def test_summary_figures_render(figure: pn.ggplot, tmp_path: Path) -> None:
    """Render Each Figure of Yearly Summaries."""
    figure.save(tmp_path / "figure.png", dpi=30, verbose=False)
    assert (tmp_path / "figure.png").stat().st_size

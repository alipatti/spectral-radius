import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Literal

import alipatti as ap
import numpy as np
import polars as pl
from cyclopts import App

from polarization.data.anes import load_anes
from polarization.data.gss import load_gss
from polarization.data.survey import Survey
from polarization.estimators.groups import fit_groups
from polarization.figures import between_within, decomposition, growth_intervals, paths
from polarization.reporting import (
    changes,
    estimand_draws,
    estimand_quantiles,
    group_draws,
    group_means_table,
    growth_summary,
    growth_table,
    hyperparameter_summary,
    kernel_diagnostics,
    scale_table,
    shift_numbers,
    yearly_summary,
)
from polarization.reporting import decomposition as decompose
from polarization.robustness import invariance_specs, run
from polarization.specification import BASELINE, Spec, fit, prepare

type Source = Literal["gss", "anes"]

OUTPUT = Path("output")
SOURCES: dict[Source, tuple[Callable[[], Survey], Spec]] = {
    "gss": (load_gss, BASELINE),
    "anes": (load_anes, replace(BASELINE, start=2004, end=None)),
}

app = App(help="Fit the latent covariance model and its robustness checks.")


@app.command(name="fit")
def fit_headline(source: Source = "gss") -> None:
    """Fit the Headline Spec and Write Posterior Summaries."""
    load, baseline = SOURCES[source]
    rng = np.random.default_rng(1988)
    survey = load()
    result = fit(survey, baseline, rng)
    stage = result.first_stage
    prepared = prepare(survey, baseline)
    groups = {
        grouping: fit_groups(prepared, stage, grouping)
        for grouping in prepared.groupings
    }
    directory = OUTPUT / source
    directory.mkdir(parents=True, exist_ok=True)
    estimand_quantiles(result, rng).write_csv(directory / "estimands.csv")
    estimand_draws(result, rng).write_parquet(directory / "draws.parquet")
    scale_table(stage.thresholds).write_csv(directory / "scales.csv")
    kernel_diagnostics(result).write_csv(directory / "kernels.csv")
    hyperparameter_summary(result.posterior.hyperparameters).write_csv(
        directory / "hyperparameters.csv"
    )

    if groups:
        group_draws(result, groups, rng).write_parquet(directory / "groups.parquet")
        group_means_table(groups, stage.items).write_csv(directory / "group-means.csv")


@app.command
def robustness(source: Source = "gss") -> None:
    """Refit Without Items That Reject Invariance and Save the Draws."""
    load, baseline = SOURCES[source]
    survey = load()
    draws = run(survey, invariance_specs(survey, baseline))
    directory = OUTPUT / "draws"
    directory.mkdir(parents=True, exist_ok=True)
    draws.write_parquet(directory / f"{source}-invariance.parquet")


@app.command
def figures() -> None:
    """Draw Figures and Tables From Every Saved Fit and Robustness Check."""
    numbers = {}

    for path in sorted(OUTPUT.glob("*/draws.parquet")):
        summary = yearly_summary(decompose(pl.read_parquet(path)))
        figure = decomposition(summary)
        ap.plot.save_figure(
            figure, f"{path.parent.name}-decomposition", OUTPUT / "figures"
        )

    for path in sorted(OUTPUT.glob("*/groups.parquet")):
        draws = pl.read_parquet(path)

        for (grouping,), subset in draws.partition_by("grouping", as_dict=True).items():
            figure = between_within(yearly_summary(subset))
            name = f"{path.parent.name}-{grouping}"
            ap.plot.save_figure(figure, name, OUTPUT / "figures")

    for path in sorted((OUTPUT / "draws").glob("*.parquet")):
        draws = pl.read_parquet(path)
        growth = growth_summary(draws)
        baseline = draws["spec"].unique().sort().first()
        figures = {
            "headline": paths(yearly_summary(draws.filter(spec=baseline))),
            "paths": paths(yearly_summary(changes(draws))),
            "growth": growth_intervals(growth),
        }

        for name, figure in figures.items():
            ap.plot.save_figure(figure, f"{path.stem}-{name}", OUTPUT / "figures")

        tables = OUTPUT / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        growth_table(growth).write_csv(tables / f"{path.stem}-growth.csv")
        numbers[path.stem] = shift_numbers(growth)

    (OUTPUT / "numbers.json").write_text(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    app()

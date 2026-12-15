import json
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Literal

import alipatti as ap
import numpy as np
import polars as pl
from cyclopts import App

from polarization.cache import cached_fit
from polarization.data.anes import load_anes
from polarization.data.gss import load_gss
from polarization.data.survey import Survey
from polarization.ellipses import Pair, covariance_panels, group_panels, items
from polarization.estimators.correction import Correction
from polarization.figures import between_within, decomposition, growth_intervals, paths
from polarization.latent import LatentFit
from polarization.reporting import (
    changes,
    estimand_draws,
    estimand_quantiles,
    group_draws,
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
from polarization.specification import BASELINE, Spec, prepare

type Source = Literal["gss", "anes"]

OUTPUT = Path("output")
SOURCES: dict[Source, tuple[Callable[[], Survey], Spec]] = {
    "gss": (load_gss, BASELINE),
    "anes": (load_anes, replace(BASELINE, start=2004, end=None)),
}

# item pairs whose latest-year covariance shows one factor or term most clearly,
# picked by screening every pair. a figure is drawn for each source (and cut)
FACTOR_PAIRS: dict[Source, tuple[Pair, ...]] = {
    "gss": (
        Pair("Scale", ("nateduc", "homosex")),
        Pair("Concentration", ("helppoor", "eqwlth")),
        Pair("Reinforcement", ("nateduc", "natspac")),
    )
}
GROUP_PAIRS: dict[tuple[Source, str], tuple[Pair, ...]] = {
    ("gss", "party"): (
        Pair("Within", ("natcrime", "natdrug")),
        Pair("Cross-Cutting", ("cappun", "abhlth")),
        Pair("Aligned", ("helppoor", "helpsick")),
    )
}

app = App(help="Fit the latent covariance model and its robustness checks.")


@app.command(name="fit")
def fit_headline(source: Source = "gss", correction: Correction = "bootstrap") -> None:
    """Fit the Headline Spec and Write Posterior Summaries.

    The jackknife correction writes next to the headline, as a robustness check.
    """
    load, baseline = SOURCES[source]
    rng = np.random.default_rng(1988)
    spec = replace(baseline, correction=correction)
    survey = load()
    result, groups = cached_fit(source, survey, spec, rng)
    stage = result.first_stage
    directory = OUTPUT / (
        source if correction == "bootstrap" else f"{source}-{correction}"
    )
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

    # point estimates for drawing latent covariances, after every draw above so
    # that adding them leaves the other outputs' random numbers unchanged
    prepared = prepare(survey, spec)
    LatentFit.from_fit(result, prepared, groups, rng).save(directory)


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

    ellipses = [
        (f"{source}-factor-ellipses", source, pairs, covariance_panels)
        for source, pairs in FACTOR_PAIRS.items()
    ] + [
        (
            f"{source}-{grouping}-ellipses",
            source,
            pairs,
            partial(group_panels, grouping=grouping),
        )
        for (source, grouping), pairs in GROUP_PAIRS.items()
    ]

    for name, source, pairs, draw in ellipses:
        latent = LatentFit.load(OUTPUT / source)
        ap.plot.save_figure(draw(latent, pairs), name, OUTPUT / "figures")
        # the paper lists each figure's items under it from this file
        labels = latent.labels(items(pairs))
        (OUTPUT / "figures" / f"{name}.json").write_text(json.dumps(labels, indent=2))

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

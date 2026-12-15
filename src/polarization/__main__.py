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
from polarization.ellipses import (
    Layout,
    Pair,
    covariance_layers,
    group_layers,
    items,
    panels,
)
from polarization.estimators.correction import Correction
from polarization.figures import (
    between_within,
    decomposition,
    growth_intervals,
    paths,
    total,
)
from polarization.latent import LatentFit
from polarization.reporting import (
    changes,
    estimand_draws,
    estimand_quantiles,
    group_decomposition,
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
# picked by screening every pair on the same estimates, so each overstates its
# feature a little
ELLIPSES: dict[str, tuple[Source, Layout, tuple[Pair, ...]]] = {
    "gss-factor-ellipses": (
        "gss",
        covariance_layers,
        (
            Pair("Scale", ("nateduc", "homosex")),
            Pair("Concentration", ("helppoor", "eqwlth")),
            Pair("Reinforcement", ("nateduc", "natspac")),
        ),
    ),
    "gss-party-ellipses": (
        "gss",
        partial(group_layers, grouping="party"),
        (
            Pair("Within", ("natcrime", "natdrug")),
            Pair("Cross-Cutting", ("cappun", "abhlth")),
            Pair("Aligned", ("helppoor", "helpsick")),
        ),
    ),
    "gss-endpoint-ellipses": (
        "gss",
        covariance_layers,
        tuple(Pair("", ("helpsick", "helppoor"), index) for index in (0, -1)),
    ),
}

# the second row of the decomposition splits growth by this cut
DECOMPOSITION_GROUPING = "party"

app = App(help="Fit the latent covariance model and its robustness checks.")


@app.command(name="fit")
def fit_headline(source: Source = "gss", correction: Correction = "iterated") -> None:
    """Fit the Headline Spec and Write Posterior Summaries.

    Other corrections write next to the headline, as robustness checks.
    """
    load, baseline = SOURCES[source]
    rng = np.random.default_rng(1988)
    spec = replace(baseline, correction=correction)
    survey = load()
    result, groups = cached_fit(source, survey, spec, rng)
    stage = result.first_stage
    directory = OUTPUT / (
        source if correction == "iterated" else f"{source}-{correction}"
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

    # point estimates for drawing latent covariances, on their own stream so the
    # draws above don't depend on them
    prepared = prepare(survey, spec)
    LatentFit.from_fit(result, prepared, groups, rng.spawn(1)[0]).save(directory)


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

    for directory in sorted(path.parent for path in OUTPUT.glob("*/draws.parquet")):
        source = directory.name
        summary = yearly_summary(
            decompose(pl.read_parquet(directory / "draws.parquet"))
        )
        groups = pl.read_parquet(directory / "groups.parquet")
        terms = groups.filter(grouping=DECOMPOSITION_GROUPING)
        figures = {
            "total": total(summary),
            "decomposition": decomposition(
                summary, yearly_summary(group_decomposition(terms))
            ),
        } | {
            grouping: between_within(yearly_summary(subset))
            for (grouping,), subset in groups.partition_by(
                "grouping", as_dict=True
            ).items()
        }

        for name, figure in figures.items():
            ap.plot.save_figure(figure, f"{source}-{name}", OUTPUT / "figures")

    for name, (source, layers, pairs) in ELLIPSES.items():
        latent = LatentFit.load(OUTPUT / source)
        ap.plot.save_figure(panels(latent, pairs, layers), name, OUTPUT / "figures")
        # the paper names each figure's years and items from this file
        context = {
            "years": sorted({pair.year(latent) for pair in pairs}),
            "base": latent.years[0],
            "items": latent.labels(items(pairs)),
        }
        (OUTPUT / "figures" / f"{name}.json").write_text(json.dumps(context, indent=2))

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

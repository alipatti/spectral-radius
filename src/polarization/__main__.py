import json
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

import alipatti as ap
import numpy as np
import polars as pl
from cyclopts import App, Parameter

from polarization.cache import cached_fit
from polarization.data.anes import load_anes
from polarization.data.gss import load_gss
from polarization.data.survey import Survey
from polarization.diagnostics.copula import copula_checks
from polarization.ellipses import (
    Layout,
    Pair,
    covariance_layers,
    group_layers,
    items,
    model_layers,
    panels,
)
from polarization.estimators.correction import Correction
from polarization.figures import (
    copula_misfit,
    decomposition,
    shares,
    total,
)
from polarization.figures import robustness as robustness_figure
from polarization.latent import LatentFit
from polarization.reporting import decomposition as decompose
from polarization.reporting import (
    endpoint_growth,
    estimand_draws,
    estimand_quantiles,
    group_decomposition,
    group_draws,
    hyperparameter_summary,
    kernel_diagnostics,
    scale_table,
    yearly_summary,
)
from polarization.robustness import (
    correction_specs,
    invariance_specs,
    link_specs,
    run,
    scale_specs,
)
from polarization.specification import BASELINE, Spec, prepare

type Source = Literal["gss", "anes"]
type Check = Literal["invariance", "correction", "scale", "link"]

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
    "gss-model-ellipses": (
        "gss",
        model_layers,
        tuple(Pair("", ("premarsx", "homosex"), index) for index in (0, -1)),
    ),
    "gss-endpoint-ellipses": (
        "gss",
        partial(covariance_layers, cells=True),
        tuple(Pair("", ("premarsx", "homosex"), index) for index in (0, -1)),
    ),
}

# the decomposition's second row and the shares figure split the norm by this cut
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
def robustness(
    source: Source = "gss",
    checks: Annotated[tuple[Check, ...], Parameter(consume_multiple=True)] = (
        "invariance",
        "correction",
        "scale",
        "link",
    ),
) -> None:
    """Fit Each Check's Alternatives to the Headline Spec and Save the Draws.

    The invariance check frees or drops items that reject invariance, and the
    correction check swaps the bootstrap's bias estimate for the jackknife's.
    The scale check varies scale identification and binary imputation.
    The link check fits logit margins with a Gaussian copula.
    """
    load, baseline = SOURCES[source]
    survey = load()
    specs = {
        "invariance": lambda: invariance_specs(survey, baseline),
        "correction": lambda: correction_specs(baseline),
        "scale": lambda: scale_specs(survey, baseline),
        "link": lambda: link_specs(baseline),
    }
    directory = OUTPUT / "draws"
    directory.mkdir(parents=True, exist_ok=True)

    for check in checks:
        draws = run(survey, specs[check]())
        draws.write_parquet(directory / f"{source}-{check}.parquet")


@app.command
def diagnostics(source: Source = "gss") -> None:
    """Test the Gaussian Copula on Every Pair-Year and Save the Statistics."""
    load, baseline = SOURCES[source]
    directory = OUTPUT / "diagnostics"
    directory.mkdir(parents=True, exist_ok=True)
    checks = copula_checks(prepare(load(), baseline))
    checks.write_parquet(directory / f"{source}-copula.parquet")


@app.command
def figures() -> None:
    """Draw Figures and Tables From Every Saved Fit, Diagnostic, and Robustness Check."""
    for directory in sorted(path.parent for path in OUTPUT.glob("*/draws.parquet")):
        source = directory.name
        draws = pl.read_parquet(directory / "draws.parquet")
        summary = yearly_summary(decompose(draws))
        groups = pl.read_parquet(directory / "groups.parquet").filter(
            grouping=DECOMPOSITION_GROUPING
        )
        figures = {
            "total": total(summary),
            "decomposition": decomposition(
                summary, yearly_summary(group_decomposition(groups))
            ),
            "shares": shares(yearly_summary(groups)),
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

    for path in sorted((OUTPUT / "diagnostics").glob("*-copula.parquet")):
        figure = copula_misfit(pl.read_parquet(path))
        ap.plot.save_figure(figure, path.stem, OUTPUT / "figures")

    checks: dict[str, dict[str, pl.DataFrame]] = {}

    for path in sorted((OUTPUT / "draws").glob("*.parquet")):
        source, check = path.stem.split("-", 1)
        draws = pl.read_parquet(path).drop("spec")
        checks.setdefault(source, {})[check] = endpoint_growth(draws)

    for source, fits in checks.items():
        headline = endpoint_growth(pl.read_parquet(OUTPUT / source / "draws.parquet"))
        figure = robustness_figure(headline, fits)
        # centering panels scrambles a grid whose rows have free scales
        ap.plot.save_figure(
            figure, f"{source}-robustness", OUTPUT / "figures", center=False
        )


if __name__ == "__main__":
    app()

import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

import alipatti as ap
import numpy as np
import polars as pl
from cyclopts import App, Parameter

from polarization.cache import cached_fit
from polarization.data.voteview import Chamber, history
from polarization.data.voteview import load as load_votes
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
from polarization.estimators.first_stage import MissingPairsError, fit_first_stage
from polarization.figures import (
    concentration,
    copula_misfit,
    decomposition,
    shares,
    survey_factors,
    total,
)
from polarization.figures import robustness as robustness_figure
from polarization.latent import LatentFit
from polarization.reporting import (
    correlation_table,
    cut_table,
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
from polarization.reporting import decomposition as decompose
from polarization.robustness import (
    correction_specs,
    invariance_specs,
    link_specs,
    run,
    scale_specs,
)
from polarization.sources import Source, load_source
from polarization.specification import prepare

type Check = Literal["invariance", "correction", "scale", "link"]

OUTPUT = Path("output")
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


@app.command
def rollcall_history() -> None:
    """Cache all Voteview rolls and estimate concentration by chamber and Congress."""
    directory = OUTPUT / "voteview"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for chamber, congress, survey in history():
        try:
            (value,) = fit_first_stage(survey).concentration
        except MissingPairsError:
            value = None

        print(chamber, congress, survey.items.height, value)
        rows.append(
            {
                "chamber": chamber,
                "congress": congress,
                "year": survey.items["year"][0],
                "rolls": survey.items.height,
                "concentration": value,
            }
        )
    pl.DataFrame(rows).sort("chamber", "year").write_parquet(
        directory / "history.parquet"
    )


@app.command
def rollcalls(
    chamber: Chamber,
    congress: int,
    rolls: Annotated[tuple[int, ...], Parameter(consume_multiple=True)],
) -> None:
    """Fit Selected Roll Calls for One Chamber and Congress."""
    survey = load_votes(chamber, congress, roll_numbers=rolls)

    if survey.items.height < 2:
        raise ValueError("Select at Least Two Contested Votes")

    stage = fit_first_stage(survey)
    selection = "-".join(map(str, sorted(set(rolls))))
    directory = OUTPUT / "voteview" / f"{chamber}-{congress}" / selection
    directory.mkdir(parents=True, exist_ok=True)
    survey.items.write_parquet(directory / "items.parquet")
    correlation_table(stage).write_parquet(directory / "correlations.parquet")
    cut_table(stage.thresholds).write_parquet(directory / "cuts.parquet")
    pl.DataFrame(
        {
            "year": stage.years,
            "estimand": "concentration",
            "value": stage.concentration,
        }
    ).write_csv(directory / "estimands.csv")


@app.command(name="fit")
def fit_headline(
    source: Source = "gss",
    correction: Correction = "iterated",
    *,
    country: str | None = None,
) -> None:
    """Fit One Survey, Specifying --country for ESS.

    Other corrections write next to the headline, as robustness checks.
    """
    sample = load_source(source, country)
    name, survey, baseline = sample.name, sample.survey, sample.baseline
    rng = np.random.default_rng(1988)
    spec = replace(baseline, correction=correction)
    directory = OUTPUT / (name if correction == "iterated" else f"{name}-{correction}")
    directory.mkdir(parents=True, exist_ok=True)
    prepared = prepare(survey, spec)

    result, groups = cached_fit(name, survey, spec, rng)
    stage = result.first_stage
    metadata = {
        "source": name,
        "years": stage.years.tolist(),
        "correction": correction,
        "census": prepared.census,
        "scale_model": result.posterior is not None,
        "groupings": prepared.groupings,
        "design": prepared.respondents.group_by("year")
        .agg(
            clustered=pl.col("psu").is_not_null().any(),
            stratified=pl.col("stratum").is_not_null().any(),
        )
        .sort("year")
        .to_dicts(),
    }
    (directory / "fit.json").write_text(json.dumps(metadata, indent=2))
    estimand_quantiles(result, rng).write_csv(directory / "estimands.csv")
    estimand_draws(result, rng).write_parquet(directory / "draws.parquet")
    scale_table(stage.thresholds).write_csv(directory / "scales.csv")
    kernel_diagnostics(result).write_csv(directory / "kernels.csv")
    hyperparameter_summary(
        result.posterior.hyperparameters if result.posterior else None
    ).write_csv(directory / "hyperparameters.csv")

    if groups:
        group_draws(result, groups, rng).write_parquet(directory / "groups.parquet")

    # point estimates for drawing latent covariances, on their own stream so the
    # draws above don't depend on them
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
    *,
    country: str | None = None,
) -> None:
    """Fit Each Check's Alternatives to the Headline Spec and Save the Draws.

    The invariance check frees or drops items that reject invariance, and the
    correction check swaps the bootstrap's bias estimate for the jackknife's.
    The scale check varies scale identification and binary imputation.
    The link check fits logit margins with a Gaussian copula.
    """
    sample = load_source(source, country)
    name, survey, baseline = sample.name, sample.survey, sample.baseline
    specs = {
        "invariance": lambda: invariance_specs(survey, baseline),
        "correction": lambda: correction_specs(baseline),
        "scale": lambda: scale_specs(survey, baseline),
        "link": lambda: link_specs(baseline),
    }
    directory = OUTPUT / "draws"
    directory.mkdir(parents=True, exist_ok=True)

    for check in checks:
        alternatives = specs[check]()
        path = directory / f"{name}-{check}.parquet"

        if alternatives:
            run(survey, alternatives).write_parquet(path)
        else:
            # an earlier run's draws no longer describe this check
            path.unlink(missing_ok=True)


@app.command
def diagnostics(source: Source = "gss", *, country: str | None = None) -> None:
    """Test the Gaussian Copula on Every Pair-Year and Save the Statistics."""
    sample = load_source(source, country)
    name, survey, baseline = sample.name, sample.survey, sample.baseline
    directory = OUTPUT / "diagnostics"
    directory.mkdir(parents=True, exist_ok=True)
    checks = copula_checks(prepare(survey, baseline))
    checks.write_parquet(directory / f"{name}-copula.parquet")


@app.command
def other_surveys() -> None:
    """Compare the Headline Norm Factors Across Repeated Surveys."""
    sources = {"gss": "GSS", "anes": "ANES", "ces": "CES", "ess-DE": "ESS (Germany)"}
    summaries = {
        label: yearly_summary(
            decompose(pl.read_parquet(OUTPUT / source / "draws.parquet"))
        )
        for source, label in sources.items()
        if (OUTPUT / source / "draws.parquet").exists()
    }

    archive = OUTPUT / "voteview" / "history.parquet"
    if archive.exists():
        rolls = pl.read_parquet(archive).filter(pl.col("congress").is_between(101, 118))
        for chamber in ("House", "Senate"):
            estimates = rolls.filter(chamber=chamber).select(
                "year",
                estimand=pl.lit("concentration"),
                draw=pl.lit(0),
                value="concentration",
            )
            summaries[chamber] = yearly_summary(decompose(estimates))

    if summaries:
        ap.plot.save_figure(
            survey_factors(summaries), "other-surveys", OUTPUT / "figures"
        )


@app.command
def figures() -> None:
    """Draw Figures and Tables From Every Saved Fit, Diagnostic, and Robustness Check."""
    other_surveys()

    for directory in sorted(path.parent for path in OUTPUT.glob("*/draws.parquet")):
        source = directory.name
        draws = pl.read_parquet(directory / "draws.parquet")
        manifest = directory / "fit.json"
        metadata = json.loads(manifest.read_text()) if manifest.exists() else {}
        standardized = not metadata.get("scale_model", True)
        figures = {}

        if standardized:
            figures["concentration"] = concentration(
                yearly_summary(draws.filter(estimand="concentration"))
            )
        else:
            summary = yearly_summary(decompose(draws))
            figures["total"] = total(summary)

        if (
            not standardized
            and (directory / "groups.parquet").exists()
            and DECOMPOSITION_GROUPING
            in metadata.get("groupings", [DECOMPOSITION_GROUPING])
        ):
            groups = pl.read_parquet(directory / "groups.parquet").filter(
                grouping=DECOMPOSITION_GROUPING
            )
            figures["shares"] = shares(yearly_summary(groups))

            figures["decomposition"] = decomposition(
                summary, yearly_summary(group_decomposition(groups))
            )

        for name, figure in figures.items():
            ap.plot.save_figure(figure, f"{source}-{name}", OUTPUT / "figures")

    for name, (source, layers, pairs) in ELLIPSES.items():
        if not (OUTPUT / source / "variances.parquet").exists():
            continue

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
        checks_frame = pl.read_parquet(path)

        if checks_frame.is_empty():
            continue

        figure = copula_misfit(checks_frame)
        ap.plot.save_figure(figure, path.stem, OUTPUT / "figures")

    checks: dict[str, dict[str, pl.DataFrame]] = {}

    for path in sorted((OUTPUT / "draws").glob("*.parquet")):
        source, check = path.stem.rsplit("-", 1)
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

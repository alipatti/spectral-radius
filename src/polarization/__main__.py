import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Annotated

import alipatti as ap
import numpy as np
import polars as pl
from cyclopts import App, Parameter
from loguru import logger

from polarization.cache import cached_fit
from polarization.diagnostics.copula import copula_checks
from polarization.ellipses import items, panels
from polarization.estimators.correction import Correction
from polarization.estimators.first_stage import MissingPairsError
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
    Check,
    correction_specs,
    invariance_specs,
    link_specs,
    run,
    scale_specs,
)
from polarization.sources import PAPER, Sample, resolve
from polarization.specification import prepare

OUTPUT = Path("output")
DECOMPOSITION_GROUPING = "party"

app = App(help="Fit the latent covariance model and its robustness checks.")


@dataclass(frozen=True)
class Manifest:
    name: str
    label: str
    series: str
    correction: Correction
    scale_model: bool
    groupings: list[str]


def _fit(sample: Sample, correction: Correction | None = None) -> None:
    survey = sample.load()
    spec = sample.baseline
    directory = OUTPUT / sample.name

    if correction is not None and correction != spec.correction:
        spec = replace(spec, correction=correction)
        directory = directory / "corrections" / correction

    rng = np.random.default_rng(1988)
    result, groups = cached_fit(
        sample.name,
        survey,
        spec,
        rng,
    )
    prepared = prepare(survey, spec)
    directory.mkdir(parents=True, exist_ok=True)
    estimand_quantiles(result, rng).write_csv(directory / "estimands.csv")
    estimand_draws(result, rng).write_parquet(directory / "draws.parquet")
    scale_table(result.first_stage.thresholds).write_csv(directory / "scales.csv")
    kernel_diagnostics(result).write_csv(directory / "kernels.csv")
    hyperparameters = directory / "hyperparameters.csv"
    group_path = directory / "groups.parquet"

    if result.posterior is None:
        hyperparameters.unlink(missing_ok=True)
        group_path.unlink(missing_ok=True)
    else:
        hyperparameter_summary(result.posterior.hyperparameters).write_csv(
            hyperparameters
        )

        if groups:
            group_draws(result, groups, rng).write_parquet(group_path)

    LatentFit.from_fit(
        result,
        prepared,
        groups,
        rng.spawn(1)[0],
    ).save(directory)

    if spec == sample.baseline:
        manifest = Manifest(
            name=sample.name,
            label=sample.label,
            series=sample.series,
            correction=spec.correction,
            scale_model=result.posterior is not None,
            groupings=prepared.groupings,
        )
        (directory / "fit.json").write_text(json.dumps(asdict(manifest), indent=2))


@app.command
def fit(source: str, *args: str, correction: Correction | None = None) -> None:
    """Fit One Sample Under Its Headline or an Alternative Correction."""
    _fit(resolve(source, *args), correction)


@app.command
def fit_paper() -> None:
    """Fit Each Paper Sample With Complete Pair Coverage."""
    for sample in PAPER:
        try:
            _fit(sample)
        except MissingPairsError as error:
            logger.warning("Skipping {}. {}", sample.name, error)


@app.command
def robustness(
    source: str,
    *args: str,
    checks: Annotated[tuple[Check, ...], Parameter(consume_multiple=True)] = (
        "invariance",
        "correction",
        "scale",
        "link",
    ),
) -> None:
    """Fit Each Check's Alternatives to the Headline Spec and Save the Draws."""
    sample = resolve(source, *args)
    survey, baseline = sample.load(), sample.baseline
    specs = {
        "invariance": lambda: invariance_specs(survey, baseline),
        "correction": lambda: correction_specs(baseline),
        "scale": lambda: scale_specs(survey, baseline),
        "link": lambda: link_specs(baseline),
    }
    directory = OUTPUT / sample.name / "checks"
    directory.mkdir(parents=True, exist_ok=True)

    for check in checks:
        alternatives = specs[check]()
        alternatives.extend(sample.extra_specs.get(check, ()))
        path = directory / f"{check}.parquet"

        if alternatives:
            run(survey, alternatives).write_parquet(path)
        else:
            path.unlink(missing_ok=True)


@app.command
def diagnostics(source: str, *args: str) -> None:
    """Test the Gaussian Copula on Every Pair-Year and Save the Statistics."""
    sample = resolve(source, *args)
    checks = copula_checks(prepare(sample.load(), sample.baseline))
    directory = OUTPUT / sample.name
    directory.mkdir(parents=True, exist_ok=True)
    checks.write_parquet(directory / "copula.parquet")


def _missing_draws() -> list[str]:
    return [
        sample.name
        for sample in PAPER
        if not (OUTPUT / sample.name / "draws.parquet").is_file()
    ]


def _series_summaries() -> dict[str, pl.DataFrame]:
    """Measure Growth From Each Series' First Year Across All Its Samples."""
    series = defaultdict(list)

    for sample in PAPER:
        series[sample.series].append(OUTPUT / sample.name / "draws.parquet")

    return {
        label: yearly_summary(decompose(pl.read_parquet(paths)))
        for label, paths in series.items()
    }


@app.command
def other_surveys() -> None:
    """Compare the Headline Norm Factors Across All Paper Samples."""
    if missing := _missing_draws():
        raise FileNotFoundError(f"Missing Draws for {', '.join(missing)}")

    ap.plot.save_figure(
        survey_factors(_series_summaries()), "other-surveys", OUTPUT / "figures"
    )


def _ellipses(sample: Sample) -> None:
    latent = LatentFit.load(OUTPUT / sample.name)

    for key, (layers, pairs) in sample.ellipses.items():
        name = f"{sample.name}-{key}-ellipses"
        ap.plot.save_figure(panels(latent, pairs, layers), name, OUTPUT / "figures")
        context = {
            "years": sorted({pair.year(latent) for pair in pairs}),
            "base": latent.years[0],
            "items": latent.labels(items(pairs)),
        }
        (OUTPUT / "figures" / f"{name}.json").write_text(json.dumps(context, indent=2))


@app.command
def figures() -> None:
    """Draw Figures From Saved Headline Fits and Their Checks."""
    if missing := _missing_draws():
        logger.warning(
            "Skipping Other Surveys. Missing Draws for {}", ", ".join(missing)
        )
    else:
        other_surveys()

    illustrations = {s.name: s for s in PAPER if s.ellipses}

    for path in sorted(OUTPUT.glob("*/fit.json")):
        manifest = Manifest(**json.loads(path.read_text()))
        name = manifest.name
        directory = path.parent
        logger.info(
            "Drawing {} ({} series, {} correction)",
            manifest.label,
            manifest.series,
            manifest.correction,
        )
        draws = pl.read_parquet(directory / "draws.parquet")
        plots = {}

        if manifest.scale_model:
            summary = yearly_summary(decompose(draws))
            plots["total"] = total(summary)

            if DECOMPOSITION_GROUPING in manifest.groupings:
                groups = pl.read_parquet(directory / "groups.parquet").filter(
                    grouping=DECOMPOSITION_GROUPING
                )
                plots["shares"] = shares(yearly_summary(groups))
                plots["decomposition"] = decomposition(
                    summary, yearly_summary(group_decomposition(groups))
                )
        else:
            plots["concentration"] = concentration(
                yearly_summary(draws.filter(estimand="concentration"))
            )

        copula = directory / "copula.parquet"

        if copula.is_file() and not (checks := pl.read_parquet(copula)).is_empty():
            plots["copula"] = copula_misfit(checks)

        for key, plot in plots.items():
            ap.plot.save_figure(plot, f"{name}-{key}", OUTPUT / "figures")

        if name in illustrations:
            _ellipses(illustrations[name])

        fits = {
            check.stem: endpoint_growth(pl.read_parquet(check).drop("spec"))
            for check in sorted((directory / "checks").glob("*.parquet"))
        }

        if fits:
            ap.plot.save_figure(
                robustness_figure(endpoint_growth(draws), fits),
                f"{name}-robustness",
                OUTPUT / "figures",
                center=False,
            )


if __name__ == "__main__":
    app()

"""Plot Yearly and Growth Summaries of the Estimands and Their Robustness Checks.

Summary frames have columns `estimand`, `p05`, `p50`, and `p95`, plus `year`
for yearly paths.
"""

import math
from collections.abc import Sequence
from typing import Any, Literal

import alipatti as ap
import plotnine as pn
import polars as pl
from mizani.breaks import breaks_extended

# mathtext for each estimand, without dollar signs so labels can build on them
SYMBOLS = {
    "squared_norm": r"\|\Sigma_t\|^2",
    "trace": r"\mathrm{tr}\,\Sigma_t",
    "concentration": r"P(R_t)",
    "reinforcement": r"\gamma_t",
}

# faint dotted lines mark a reference level, like zero or the base year's spread
REFERENCE: dict[str, Any] = {
    "color": "black",
    "linetype": "dotted",
    "size": 0.3,
    "alpha": 0.5,
}

THEME = ap.plot.theme_ali() + pn.theme(
    axis_title=pn.element_blank(),
    legend_title=pn.element_blank(),
    legend_position="bottom",
)


# words only: the estimands section ties each to its formula
FACTORS = {
    "trace": "Scale",
    "concentration": "Concentration",
    "reinforcement": "Reinforcement",
}
TERMS = {"within_term": "Within", "between_term": "Between", "cross_term": "Cross"}
# within is the rest, and would flatten these on a shared axis
SHARES = {"between_share": "Between", "cross_share": "Cross"}

# log changes are plotted as is and labeled by the percent change they imply
PERCENTS = (-0.25, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
PERCENT_BREAKS = [math.log1p(p) for p in PERCENTS]
PERCENT_LABELS = [f"{p:+.0%}".replace("+0%", "0%") for p in PERCENTS]
LOG_PERCENT = pn.scale_y_continuous(breaks=PERCENT_BREAKS, labels=PERCENT_LABELS)
FIGURE_HEIGHT = 2.4
# short enough to share a page with the total
DECOMPOSITION_HEIGHT = 3.2


def _bands(data: pl.DataFrame) -> pn.ggplot:
    """Draw Each Year's Median and 90% Band in One Color, Over a Zero Line."""
    color = ap.plot.palette()[0]
    return (
        pn.ggplot(data, pn.aes("year", "p50"))
        + pn.geom_hline(yintercept=0, **REFERENCE)
        + pn.geom_ribbon(pn.aes(ymin="p05", ymax="p95"), fill=color, alpha=0.3)
        + pn.geom_line(color=color)
        + THEME
    )


def concentration(summary: pl.DataFrame) -> pn.ggplot:
    """Plot the Mean Squared Latent Correlation, Including the Diagonal."""
    if summary.height == 1:
        return (
            pn.ggplot(summary, pn.aes("factor(year)", "p50", ymin="p05", ymax="p95"))
            + pn.geom_pointrange(color=ap.plot.palette()[0])
            + THEME
            + pn.theme(figure_size=(6.5, FIGURE_HEIGHT))
        )

    return _bands(summary) + pn.theme(figure_size=(6.5, FIGURE_HEIGHT))


def total(summary: pl.DataFrame) -> pn.ggplot:
    """Plot Log Growth in the Squared Norm."""
    return (
        _bands(summary.filter(estimand="squared_norm"))
        + LOG_PERCENT
        + pn.theme(figure_size=(6.5, FIGURE_HEIGHT))
    )


def _small_multiples(
    summary: pl.DataFrame,
    labels: dict[str, str],
    scale: pn.scale_y_continuous,
    scales: Literal["fixed", "free_y"] = "fixed",
    nrow: int = 1,
    height: float = FIGURE_HEIGHT,
) -> pn.ggplot:
    """Give Each Estimand Its Own Panel, on a Shared Axis Unless `scales` Frees It."""
    names = pl.Enum(labels.values())
    estimand = pl.col("estimand")
    data = summary.filter(estimand.is_in(list(labels))).with_columns(
        estimand.replace_strict(labels).cast(names)
    )
    return (
        _bands(data)
        + pn.facet_wrap("estimand", nrow=nrow, scales=scales)
        + scale
        + pn.theme(figure_size=(6.5, height))
    )


def decomposition(factors: pl.DataFrame, terms: pl.DataFrame) -> pn.ggplot:
    """Plot Log Growth in the Squared Norm Split Into Factors, Then Into Terms."""
    return _small_multiples(
        pl.concat((factors, terms), how="diagonal_relaxed"),
        FACTORS | TERMS,
        LOG_PERCENT,
        nrow=2,
        height=DECOMPOSITION_HEIGHT,
    )


def survey_factors(summaries: dict[str, pl.DataFrame]) -> pn.ggplot:
    """Repeat the Top Row of the Norm Decomposition for Each Survey."""
    data = (
        pl.concat(
            summary.with_columns(pl.col("year").cast(pl.Int64), survey=pl.lit(name))
            for name, summary in summaries.items()
        )
        .filter(pl.col("estimand").is_in(list(FACTORS)))
        .with_columns(
            pl.col("survey").cast(pl.Enum(list(summaries))),
            pl.col("estimand").replace_strict(FACTORS).cast(pl.Enum(FACTORS.values())),
        )
    )
    return (
        _bands(data.drop_nulls("p50"))
        + pn.facet_grid(rows="survey", cols="estimand", drop=False)
        + LOG_PERCENT
        + pn.theme(figure_size=(6.5, 1.15 * len(summaries)))
    )


def shares(summary: pl.DataFrame) -> pn.ggplot:
    """Plot the Between and Cross Shares of the Squared Norm on a Shared Axis."""
    return _small_multiples(
        summary,
        SHARES,
        pn.scale_y_continuous(labels=lambda values: [f"{v:.0%}" for v in values]),
    )


def copula_misfit(checks: pl.DataFrame) -> pn.ggplot:
    """Plot Each Pair-Year's Gaussian Copula RMSEA and Its Median Regression on Year."""
    return (
        pn.ggplot(checks, pn.aes("year", "rmsea"))
        + pn.geom_point(color="grey", alpha=0.25, size=0.5)
        + pn.geom_quantile(quantiles=[0.5], color=ap.plot.palette()[0])
        + pn.expand_limits(y=0)
        + THEME
        + pn.theme(figure_size=(6.5, FIGURE_HEIGHT))
    )


# the main decomposition's factors and the total they add up to
GROWTH = {"squared_norm": "Total", **FACTORS}
# robustness checks in display order, each a heading over its fits
CHECKS = {
    "invariance": "Invariance",
    "scale": "Item Set",
    "link": "Margins",
    "correction": "Correction",
}
# fits sit under their check's heading, indented by em spaces, which
# matplotlib keeps where it would strip plain ones
INDENT = "\u2003"
# rows at 1.5 times the 8.8 pt axis text, plus room for the strips and x axis
ROW_HEIGHT = 1.5 * 8.8 / 72
MARGIN_HEIGHT = 0.6
# a matplotlib dash pattern (offset, (on, off)), which plotnine's hint leaves out
LOOSE_DOTS: Any = (0, (1, 4))


def _zero_and_top(limits: tuple[float, float]) -> list[float]:
    """Keep Zero and the Largest of the Usual Breaks Inside the Limits."""
    inside = [b for b in breaks_extended(n=3)(limits) if 0 < b <= limits[1]]
    return [0.0, *inside[-1:]]


def _percent_labels(breaks: Sequence[float] | Sequence[str]) -> list[str]:
    return [f"{float(b):+.0%}".replace("+0%", "0%") for b in breaks]


def _growth(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep the Decomposition's Estimands and Turn Log Growth Into Percent Changes."""
    estimand = pl.col("estimand")
    return frame.filter(estimand.is_in(list(GROWTH))).with_columns(
        estimand.replace_strict(GROWTH).cast(pl.Enum(GROWTH.values())),
        pl.col("p05", "p50", "p95").exp() - 1,
    )


def robustness(
    headline: pl.DataFrame,
    checks: dict[str, pl.DataFrame],
) -> pn.ggplot:
    """Show Each Robustness Fit's Log Growth Over the Whole Window as One Row.

    `headline` and each check's frame summarize growth by `estimand`, and the
    checks also by spec `label`. Fits are grouped under their check's heading,
    and each group has its own zero line and headline median and 90% band.
    """
    named = {name: checks[name] for name in CHECKS if name in checks}
    groups = {
        CHECKS[name]: [
            INDENT + label.replace("`", "")
            for label in frame["label"].cast(pl.String).unique(maintain_order=True)
        ]
        for name, frame in named.items()
    }
    rows = [row for heading, fits in groups.items() for row in (heading, *fits)]
    # discrete axes run bottom to top, at positions 1, 2, ...
    position = {row: len(rows) - index for index, row in enumerate(rows)}
    spans = pl.DataFrame(
        {
            "ymin": [position[fits[-1]] - 0.5 for fits in groups.values()],
            "ymax": [position[fits[0]] + 0.5 for fits in groups.values()],
        }
    )
    references = _growth(headline).join(spans, how="cross")
    fits = _growth(
        pl.concat(
            [
                frame.with_columns(
                    label=INDENT
                    + pl.col("label").cast(pl.String).str.replace_all("`", "")
                )
                for frame in named.values()
            ]
        )
    )
    # each panel reaches equally far either side of the headline median on the
    # log axis, far enough to cover zero and every interval
    center = pl.col("p50").log1p()
    ends = (
        pl.concat([fits, references], how="diagonal")
        .unpivot(["p05", "p95"], index="estimand")
        .select("estimand", pl.col("value").log1p())
        .vstack(references.select("estimand", value=pl.lit(0.0)))
        .join(
            references.unique("estimand").select("estimand", center=center),
            on="estimand",
            validate="m:1",
        )
        .group_by("estimand")
        .agg(
            reach=(pl.col("value") - pl.col("center")).abs().max(),
            center=pl.col("center").first(),
        )
    )
    limits = pl.concat(
        [
            ends.select(
                "estimand", x=(pl.col("center") + sign * pl.col("reach")).exp() - 1
            )
            for sign in (-1, 1)
        ]
    )
    color = ap.plot.palette()[0]
    span = {"y": "ymin", "yend": "ymax"}
    return (
        pn.ggplot(fits, pn.aes("p50", "label"))
        + pn.geom_rect(
            pn.aes(xmin="p05", xmax="p95", ymin="ymin", ymax="ymax"),
            data=references,
            fill=color,
            alpha=0.15,
            inherit_aes=False,
        )
        + pn.geom_segment(
            pn.aes(x="p50", xend="p50", **span),
            data=references,
            inherit_aes=False,
            color=color,
        )
        + pn.geom_segment(pn.aes(x="p05", xend="p95", yend="label"))
        + pn.geom_point(size=1)
        + pn.facet_wrap("estimand", nrow=1, scales="free_x")
        + pn.geom_blank(pn.aes(x="x"), data=limits, inherit_aes=False)
        # log growth on the axis, labeled by percent change
        + pn.scale_x_continuous(
            trans="log1p",
            breaks=_zero_and_top,
            labels=_percent_labels,
        )
        + pn.scale_y_discrete(limits=rows[::-1])
        + THEME
        + pn.theme(
            axis_line=pn.element_blank(),
            axis_ticks=pn.element_blank(),
            # each tick is a reference level, drawn like the zero lines elsewhere
            panel_grid_major_x=pn.element_line(
                color="#00000080", linetype=LOOSE_DOTS, size=REFERENCE["size"]
            ),
            # headings in the strips' small caps, one font per row from the bottom
            # the row names read as text, so black rather than the theme's grey
            axis_text_y=pn.element_text(
                ha="left",
                color="black",
                margin={"r": 12, "unit": "pt"},
                family=[
                    ap.plot.SMALL_CAPS_FONT if row in groups else ap.plot.FONT
                    for row in rows[::-1]
                ],
            ),
            axis_text_x=pn.element_text(size=7),
            panel_spacing_x=0.05,
            plot_margin_right=0.02,
            figure_size=(6.5, MARGIN_HEIGHT + ROW_HEIGHT * len(rows)),
        )
    )

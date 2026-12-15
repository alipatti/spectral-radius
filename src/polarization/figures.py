"""Plot Yearly and Growth Summaries, Overlaying Specs Against the Baseline.

Every function takes a summary frame with columns `label`, `estimand`, and
`p05`, `p50`, `p95`, plus `year` for paths. The first `label` level is the
baseline, so "the headline with X changed" is a filter on the specs.
"""

import math
from collections.abc import Sequence
from typing import Any

import alipatti as ap
import plotnine as pn
import polars as pl

# mathtext for each estimand, without dollar signs so labels can build on them
SYMBOLS = {
    "squared_norm": r"\|\Sigma_t\|^2",
    "trace": r"\mathrm{tr}\,\Sigma_t",
    "concentration": r"P(R_t)",
    "reinforcement": r"\gamma_t",
    "between_share": r"\|B_t\|^2 / \|\Sigma_t\|^2",
    "alignment": r"\cos\theta_t",
}

LABELS = {
    **{name: f"${symbol}$" for name, symbol in SYMBOLS.items()},
    "mean_log_variance": r"Mean $\log \sigma_{tj}^2$",
    "identifying_squared_norm": rf"Identifying ${SYMBOLS['squared_norm']}$",
}

HEADLINE = ("squared_norm", "trace", "concentration")


def _labeled(summary: pl.DataFrame, estimands: Sequence[str]) -> pl.DataFrame:
    """Keep the Requested Estimands and Order Them and the Present Specs."""
    names = pl.Enum([LABELS[name] for name in estimands])
    data = summary.filter(pl.col("estimand").is_in(estimands))
    specs = pl.Enum(data["label"].cast(pl.String).unique(maintain_order=True))
    return data.with_columns(
        pl.col("estimand").replace_strict(LABELS).cast(names),
        pl.col("label").cast(pl.String).cast(specs),
    )


def _specs(data: pl.DataFrame) -> list[str]:
    """List Spec Labels in Enum Order, Baseline First."""
    return data["label"].unique().sort().cast(pl.String).to_list()


def _baseline(data: pl.DataFrame) -> pl.DataFrame:
    return data.filter(pl.col("label") == _specs(data)[0])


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


def paths(
    summary: pl.DataFrame,
    estimands: Sequence[str] = HEADLINE,
) -> pn.ggplot:
    """Draw the Baseline Band and Each Spec's Median Over Years."""
    data = _labeled(summary, estimands)
    single = data["label"].n_unique() == 1
    return (
        pn.ggplot(data, pn.aes("year", "p50", color="label"))
        + pn.geom_ribbon(
            pn.aes(ymin="p05", ymax="p95"),
            data=_baseline(data),
            fill="grey",
            alpha=0.3,
            color="none",
        )
        + pn.geom_line()
        + pn.facet_wrap("estimand", scales="free_y")
        + pn.scale_color_manual(ap.plot.palette())
        + THEME
        + pn.theme(legend_position="none" if single else "bottom")
    )


FACTORS = {
    "squared_norm": f"Total ${SYMBOLS['squared_norm']}$",
    "trace": f"Scale $({SYMBOLS['trace']})^2$",
    "concentration": f"Concentration ${SYMBOLS['concentration']}$",
    "reinforcement": f"Reinforcement ${SYMBOLS['reinforcement']}$",
}

# log changes are plotted as is and labeled by the percent change they imply
PERCENTS = (-0.25, 0.0, 0.5, 1.0, 2.0, 3.0)


def decomposition(summary: pl.DataFrame) -> pn.ggplot:
    """Plot Log Growth in the Squared Norm Above Its Three Factors."""
    factors = pl.Enum(FACTORS.values())
    panels = pl.Enum(["Total", "Factors"])
    estimand = pl.col("estimand")
    data = summary.filter(estimand.is_in(list(FACTORS))).with_columns(
        estimand.replace_strict(FACTORS).cast(factors),
        panel=pl.when(estimand == "squared_norm")
        .then(pl.lit("Total"))
        .otherwise(pl.lit("Factors"))
        .cast(panels),
    )
    return (
        pn.ggplot(data, pn.aes("year", "p50", color="estimand", fill="estimand"))
        + pn.geom_hline(yintercept=0, **REFERENCE)
        + pn.geom_ribbon(pn.aes(ymin="p05", ymax="p95"), alpha=0.3, color="none")
        + pn.geom_line()
        + pn.facet_wrap("panel", ncol=1, scales="free_y")
        + pn.scale_y_continuous(
            breaks=[math.log1p(p) for p in PERCENTS],
            labels=[f"{p:+.0%}".replace("+0%", "0%") for p in PERCENTS],
        )
        + pn.scale_color_manual(ap.plot.palette())
        + pn.scale_fill_manual(ap.plot.palette())
        + THEME
    )


SPLIT = {
    "between_share": r"Between $\|B_t\|^2$",
    "cross_share": r"Cross $2\,\mathrm{tr}(W_t B_t)$",
    "alignment": f"Alignment ${SYMBOLS['alignment']}$",
}


def between_within(summary: pl.DataFrame) -> pn.ggplot:
    """Plot the Between and Cross Shares of the Squared Norm Above the Alignment."""
    terms = pl.Enum(SPLIT.values())
    panels = pl.Enum([r"Share of $\|\Sigma_t\|^2$", "Alignment"])
    estimand = pl.col("estimand")
    data = summary.filter(estimand.is_in(list(SPLIT))).with_columns(
        estimand.replace_strict(SPLIT).cast(terms),
        panel=pl.when(estimand == "alignment")
        .then(pl.lit(panels.categories[1]))
        .otherwise(pl.lit(panels.categories[0]))
        .cast(panels),
    )
    return (
        pn.ggplot(data, pn.aes("year", "p50", color="estimand", fill="estimand"))
        + pn.geom_hline(yintercept=0, **REFERENCE)
        + pn.geom_ribbon(pn.aes(ymin="p05", ymax="p95"), alpha=0.3, color="none")
        + pn.geom_line()
        + pn.facet_wrap("panel", ncol=1, scales="free_y")
        + pn.scale_color_manual(ap.plot.palette())
        + pn.scale_fill_manual(ap.plot.palette())
        + THEME
    )


def growth_intervals(
    growth: pl.DataFrame,
    estimands: Sequence[str] = HEADLINE,
) -> pn.ggplot:
    """Compare Each Spec's Growth Interval With the Baseline's."""
    data = _labeled(growth, estimands)
    return (
        pn.ggplot(data, pn.aes(y="label"))
        + pn.geom_rect(
            pn.aes(xmin="p05", xmax="p95"),
            data=_baseline(data).drop("label"),
            ymin=float("-inf"),
            ymax=float("inf"),
            fill="grey",
            alpha=0.3,
            inherit_aes=False,
        )
        + pn.geom_errorbarh(pn.aes(xmin="p05", xmax="p95"), height=0)
        + pn.geom_point(pn.aes(x="p50"))
        + pn.scale_y_discrete(limits=_specs(data)[::-1])
        + pn.facet_wrap("estimand", scales="free_x")
        + THEME
        + pn.theme(panel_spacing_x=0.04)
    )

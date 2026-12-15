"""Draw Latent Covariances of Item Pairs Over Their Weighted Response Tables.

Each panel shows one year and one pair of items in base-year units, centered on
the year's mean. Contours are one-standard-deviation ellipses
{x : x' S^-1 x = 1} of a covariance S, a faint dotted circle marks the base
year's unit variances, and optional faint bubbles are the pair's response cells
at their latent means. Panels share limits, so sizes compare across panels, and
the circle carries the units in place of axis labels.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import alipatti as ap
import numpy as np
import plotnine as pn
import polars as pl

from polarization.estimands import split
from polarization.figures import REFERENCE, SYMBOLS, THEME
from polarization.latent import LatentFit

INK = "black"
# legend labels of the shared paths
TOTAL = r"$\Sigma_t$"
STANDARDIZED = r"$R_t$"
# unit variance on both items, the base year's normalization
BASE_YEAR = r"$I$"
STANDARDIZED_COLOR = ap.plot.palette()[2]
CELLS: dict[str, Any] = {"color": INK, "alpha": 0.12, "stroke": 0}
MAX_BUBBLE = 9
MARGIN = 1.08
# height of each label line above the plot area, as a fraction of its half-width
BAND = 0.18
LABEL: dict[str, Any] = {"size": 8, "family": ap.plot.FONT, "inherit_aes": False}
FIGURE_SIZE = (6.5, 2.95)
# horizontal space between legend entries, in points
LEGEND_GAP = 14

# groups without a color here take palette colors in order
GROUP_COLORS = {
    "Democrat": ap.plot.palette()[1],
    "Republican": ap.plot.palette()[0],
    # not grey, which reads as a reference like the total and the base year
    "Independent": ap.plot.palette()[2],
}

# a path's name is also its legend label, and points take the color of the
# path with their name
PATH = {
    "x": pl.Float64,
    "y": pl.Float64,
    "path": pl.String,
    "color": pl.String,
    "linetype": pl.String,
}
POINT = {"x": pl.Float64, "y": pl.Float64, "path": pl.String}
CELL = {"x": pl.Float64, "y": pl.Float64, "share": pl.Float64}


@dataclass(frozen=True)
class Pair:
    """Name One Panel and the Items on Its Horizontal and Vertical Axes."""

    title: str
    items: tuple[str, str]

    @property
    def comparison(self) -> str:
        """Name the Items as Vertical Versus Horizontal."""
        x, y = self.items
        return f"“{y}” v. “{x}”"


@dataclass(frozen=True)
class Layers:
    """Hold Everything One Panel Draws."""

    pair: Pair
    references: pl.DataFrame
    """Faint reference paths, with schema `PATH`."""
    contours: pl.DataFrame
    """Contours, with schema `PATH`."""
    points: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=POINT))
    """Marked positions, with schema `POINT`."""
    cells: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=CELL))
    """Response cells, with schema `CELL`, drawn as bubbles when present."""
    note: str = ""
    """Mathtext line of the panel's values."""

    @property
    def extent(self) -> float:
        frames = (self.cells, self.references, self.contours, self.points)
        coordinates = pl.concat(frame.select("x", "y") for frame in frames)
        return coordinates.select(pl.max_horizontal(pl.all().abs().max())).item()


def contour(
    covariance: np.ndarray,
    center: np.ndarray | None = None,
    path: str = TOTAL,
    color: str = INK,
    linetype: str = "solid",
    points: int = 181,
) -> pl.DataFrame:
    """Trace the One-Standard-Deviation Ellipse of a 2x2 Covariance."""
    angle = np.linspace(0, 2 * np.pi, points)
    values, vectors = np.linalg.eigh(covariance)
    x, y = (vectors * np.sqrt(values)) @ np.stack((np.cos(angle), np.sin(angle)))
    x0, y0 = np.zeros(2) if center is None else center
    return pl.DataFrame(
        {"x": x + x0, "y": y + y0, "path": path, "color": color, "linetype": linetype},
        schema=PATH,
    )


# the base year's unit variances, the dotted reference in every panel
BASE = contour(
    np.eye(2),
    path=BASE_YEAR,
    color=REFERENCE["color"],
    linetype=REFERENCE["linetype"],
)


def note(values: dict[str, float]) -> str:
    """List Each Estimand's Value on One Line."""
    return ",  ".join(
        f"${SYMBOLS[name]} = {value:.2f}$" for name, value in values.items()
    )


def response_cells(
    fit: LatentFit,
    year: int,
    pair: Pair,
    show: bool,
) -> pl.DataFrame:
    return fit.cells(year, pair.items) if show else pl.DataFrame(schema=CELL)


def group_colors(labels: Sequence[str]) -> list[str]:
    spare = iter(ap.plot.palette())
    return [GROUP_COLORS.get(label) or next(spare) for label in labels]


def _stack(panels: Sequence[Layers], frame: str) -> pl.DataFrame:
    """Stack One Frame of Every Panel, Labeled by Panel Title in Panel Order."""
    order = pl.Enum([layers.pair.title for layers in panels])
    return pl.concat(
        getattr(layers, frame).with_columns(panel=pl.lit(layers.pair.title, order))
        for layers in panels
    )


def _labels(panels: Sequence[Layers]) -> pl.DataFrame:
    order = pl.Enum([layers.pair.title for layers in panels])
    return pl.DataFrame(
        {
            "panel": [layers.pair.title for layers in panels],
            "comparison": [layers.pair.comparison for layers in panels],
            "values": [layers.note for layers in panels],
        },
        schema_overrides={"panel": order},
    )


def draw(panels: Sequence[Layers]) -> pn.ggplot:
    """Facet Panels Side by Side on Common Axes and Bubble Sizes.

    Strips carry the titles, since math in a strip would lose its small caps.
    The items and values sit in a band above each panel's plot area.
    """
    cells, references, contours, points = (
        _stack(panels, frame) for frame in ("cells", "references", "contours", "points")
    )
    limit = MARGIN * max(layers.extent for layers in panels)
    band = BAND * limit
    bubbles: list[Any] = [
        pn.geom_point(pn.aes(size="share"), data=cells, **CELLS),
        pn.scale_size_area(
            max_size=MAX_BUBBLE, limits=(0, cells.select(pl.max("share")).item())
        ),
    ]
    labels = _labels(panels)
    keys = pl.concat((references, contours)).unique("path", maintain_order=True)
    paths = keys["path"].to_list()
    return (
        pn.ggplot(contours, pn.aes("x", "y"))
        + (bubbles if len(cells) else [])
        + pn.geom_path(
            pn.aes(color="path", linetype="path"),
            data=references,
            size=REFERENCE["size"],
            alpha=REFERENCE["alpha"],
        )
        + pn.geom_path(pn.aes(color="path", linetype="path"))
        + pn.geom_point(pn.aes(color="path"), data=points, size=2, show_legend=False)
        + pn.geom_text(
            pn.aes(label="comparison"),
            data=labels,
            x=0,
            y=limit + 2 * band,
            va="top",
            **LABEL,
        )
        + pn.geom_text(
            pn.aes(label="values"),
            data=labels,
            x=0,
            y=limit + band,
            va="top",
            **LABEL,
        )
        + pn.scale_color_manual(dict(zip(paths, keys["color"])), breaks=paths)
        + pn.scale_linetype_manual(dict(zip(paths, keys["linetype"])), breaks=paths)
        + pn.facet_wrap("panel", nrow=1)
        + pn.coord_fixed(xlim=(-limit, limit), ylim=(-limit, limit + 2 * band))
        + THEME
        + pn.theme(
            axis_line=pn.element_blank(),
            axis_text=pn.element_blank(),
            axis_ticks=pn.element_blank(),
            figure_size=FIGURE_SIZE,
            plot_margin_bottom=0,
            legend_box_spacing=0,
            legend_key_spacing_x=LEGEND_GAP,
        )
    )


def covariance_panels(
    fit: LatentFit,
    pairs: Sequence[Pair],
    year: int | None = None,
    cells: bool = False,
) -> pn.ggplot:
    """Draw Each Pair's Covariance Against the Base Year's Unit Variances."""
    year = year or fit.years[-1]

    def layers(pair: Pair) -> Layers:
        values = fit.estimands(year, pair.items)
        return Layers(
            pair,
            references=BASE,
            contours=pl.concat(
                (
                    contour(fit.covariance(year, pair.items)),
                    contour(
                        fit.correlation(year, pair.items),
                        path=STANDARDIZED,
                        color=STANDARDIZED_COLOR,
                    ),
                )
            ),
            cells=response_cells(fit, year, pair, cells),
            note=note(
                {
                    name: float(getattr(values, name))
                    for name in ("trace", "concentration", "reinforcement")
                }
            ),
        )

    return draw([layers(pair) for pair in pairs])


def group_panels(
    fit: LatentFit,
    pairs: Sequence[Pair],
    grouping: str = "party",
    year: int | None = None,
    cells: bool = False,
) -> pn.ggplot:
    """Draw the Within-Group Covariance Around Each Group Mean Over the Total."""
    year = year or fit.years[-1]

    def layers(pair: Pair) -> Layers:
        covariance = fit.covariance(year, pair.items)
        groups = fit.groups(year, pair.items, grouping)
        within = covariance - groups.between
        colors = group_colors(groups.labels)
        values = split(covariance, groups.between)
        return Layers(
            pair,
            references=BASE,
            contours=pl.concat(
                [
                    contour(covariance),
                    *(
                        contour(within, mean, label, color)
                        for label, mean, color in zip(
                            groups.labels, groups.means, colors, strict=True
                        )
                    ),
                ]
            ),
            points=pl.DataFrame(
                {
                    "x": groups.means[:, 0],
                    "y": groups.means[:, 1],
                    "path": groups.labels,
                },
                schema=POINT,
            ),
            cells=response_cells(fit, year, pair, cells),
            note=note(
                {
                    "between_share": float(values.between_share),
                    "alignment": float(values.alignment),
                }
            ),
        )

    return draw([layers(pair) for pair in pairs])


def items(pairs: Sequence[Pair]) -> list[str]:
    """List the Items in Order of Appearance, Vertical Item First in Each Panel."""
    return list(dict.fromkeys(item for pair in pairs for item in pair.items[::-1]))

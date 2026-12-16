"""Draw Latent Covariances of Item Pairs as Ellipses.

Each panel shows one year and one pair of items in base-year units, centered on
the year's mean. Contours are one-standard-deviation ellipses
{x : x' S^-1 x = 1} of a covariance S, a faint dotted circle marks the base
year's unit variances, and optional faint bubbles are the pair's response cells
at their latent means. Panels share limits, so sizes compare across panels, and
the circle carries the units in place of axis labels.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import alipatti as ap
import numpy as np
import plotnine as pn
import polars as pl

from polarization.estimands import split
from polarization.figures import REFERENCE, SYMBOLS, THEME
from polarization.latent import LatentFit

# a path's name is its legend label and picks its color and linetype. points
# take the color of the path with their name
PATH = {"x": pl.Float64, "y": pl.Float64, "path": pl.String}
CELL = {"x": pl.Float64, "y": pl.Float64, "share": pl.Float64}
TILE = {
    "xmin": pl.Float64,
    "xmax": pl.Float64,
    "ymin": pl.Float64,
    "ymax": pl.Float64,
    "share": pl.Float64,
}
# cut lines between response categories, on the horizontal ("x") or vertical axis
CUT = {"axis": pl.String, "value": pl.Float64}
TILES: dict[str, Any] = {"fill": ap.plot.palette()[1], "color": "none"}
CUT_LINE: dict[str, Any] = {"color": "white", "size": 0.4}
MAX_SHADE = 0.8
CELLS: dict[str, Any] = {"color": "black", "alpha": 0.12, "stroke": 0}
MAX_BUBBLE = 9

TOTAL = r"$\Sigma_t$"
STANDARDIZED = r"$R_t$"
# unit variance on both items, the base year's normalization
BASE_YEAR = r"$I$"

GROUP_COLORS = {
    "Democrat": ap.plot.palette()[1],
    "Republican": ap.plot.palette()[0],
    # not grey, which reads as a reference like the total and the base year
    "Independent": ap.plot.palette()[2],
}
COLORS = {
    BASE_YEAR: REFERENCE["color"],
    TOTAL: "black",
    # shares the independents' color, which never appears in the same figure
    STANDARDIZED: ap.plot.palette()[2],
    **GROUP_COLORS,
}
LINETYPES = {BASE_YEAR: REFERENCE["linetype"]}

MARGIN = 1.08
# height of each label line above the plot area, as a fraction of its half-width
BAND = 0.18
LABEL: dict[str, Any] = {"size": 8, "family": ap.plot.FONT, "inherit_aes": False}
# three panels fill the text width
PANEL_WIDTH = 6.5 / 3
FIGURE_HEIGHT = 2.95
# horizontal space between legend entries, in points
LEGEND_GAP = 14


@dataclass(frozen=True)
class Pair:
    """Name One Panel, the Items on Its Horizontal and Vertical Axes, and Its Year."""

    title: str
    items: tuple[str, str]
    year_index: int = -1
    """Position in the fit's years: 0 is the base year and -1 the latest."""

    def year(self, fit: LatentFit) -> int:
        return fit.years[self.year_index]

    @property
    def listed(self) -> tuple[str, str]:
        """The Items With the Vertical One First, as Labels and Captions List Them."""
        x, y = self.items
        return y, x

    @property
    def comparison(self) -> str:
        return " v. ".join(f"“{item}”" for item in self.listed)


@dataclass(frozen=True)
class Layers:
    """Hold Everything One Panel Draws."""

    pair: Pair
    references: pl.DataFrame
    """Faint reference paths, with schema `PATH`."""
    contours: pl.DataFrame
    """Contours, with schema `PATH`."""
    points: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=PATH))
    """Marked positions, with schema `PATH`."""
    cells: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=CELL))
    """Response cells, with schema `CELL`, drawn as bubbles when present."""
    tiles: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=TILE))
    """Regions between cuts, with schema `TILE`, shaded by their responses' share."""
    cuts: pl.DataFrame = field(default_factory=lambda: pl.DataFrame(schema=CUT))
    """Cuts between response categories, with schema `CUT`."""
    note: str = ""
    """Mathtext line of the panel's values."""

    @property
    def extent(self) -> float:
        frames = (self.references, self.contours, self.points, self.cells)
        coordinates = pl.concat(frame.select("x", "y") for frame in frames)
        paths = coordinates.select(pl.max_horizontal(pl.all().abs().max())).item()
        cuts = self.cuts.select(pl.col("value").abs().max()).item()
        return max(paths, cuts or 0.0)


type Layout = Callable[[LatentFit, int, Pair], Layers]


def contour(
    covariance: np.ndarray,
    center: np.ndarray | None = None,
    path: str = TOTAL,
    points: int = 181,
) -> pl.DataFrame:
    """Trace the One-Standard-Deviation Ellipse of a 2x2 Covariance."""
    angle = np.linspace(0, 2 * np.pi, points)
    values, vectors = np.linalg.eigh(covariance)
    x, y = (vectors * np.sqrt(values)) @ np.stack((np.cos(angle), np.sin(angle)))
    x0, y0 = np.zeros(2) if center is None else center
    return pl.DataFrame({"x": x + x0, "y": y + y0, "path": path}, schema=PATH)


# the base year's unit variances, the dotted reference in every panel
BASE = contour(np.eye(2), path=BASE_YEAR)


# the factor values, then the shares of the squared norm, named as in the legends
# of the figures over time
FACTOR_NOTE = {
    name: f"${SYMBOLS[name]} = %s$"
    for name in ("trace", "concentration", "reinforcement")
}
SHARE_NOTE = {
    "within_share": "Within %s",
    "between_share": "Between %s",
    "cross_share": "Cross %s",
}


def note(values: Mapping[str, Any], templates: Mapping[str, str]) -> str:
    """Fill Each Template With Its Value on One Line, With No Negative Zeros."""
    return ",  ".join(
        template % f"{round(float(values[name]), 2) + 0.0:.2f}"
        for name, template in templates.items()
    )


def colors(names: Iterable[str]) -> dict[str, str]:
    """Give Each Path Its Fixed Color, and Others the Palette's Unused Colors."""
    spare = (color for color in ap.plot.palette() if color not in COLORS.values())
    return {name: COLORS.get(name) or next(spare) for name in names}


def covariance_layers(
    fit: LatentFit,
    year: int,
    pair: Pair,
    cells: bool = False,
) -> Layers:
    """Draw a Pair's Covariance and Correlation Against the Base Year.

    With `cells`, faint bubbles show the pair's responses.
    """
    return Layers(
        pair,
        references=BASE,
        contours=pl.concat(
            (
                contour(fit.covariance(year, pair.items)),
                contour(fit.correlation(year, pair.items), path=STANDARDIZED),
            )
        ),
        note=note(
            vars(fit.estimands(year, pair.items)),
            FACTOR_NOTE,
        ),
        cells=fit.cells(year, pair.items) if cells else pl.DataFrame(schema=CELL),
    )


def model_layers(fit: LatentFit, year: int, pair: Pair) -> Layers:
    """Draw a Pair's Latent Distribution Over Its Observed Responses.

    Axes are base-year units, not centered on the year's mean, so the cuts are
    the same in every year. Each region between cuts is shaded by the share
    giving that pair of responses, and the ellipse is the year's covariance
    around its mean. Both use the year's own first-stage estimates, not the
    walk's smoothed variances, so the ellipse is the fit to these shares.
    """
    thresholds = [fit.thresholds(item) for item in pair.items]
    bounds = [np.r_[-np.inf, cuts, np.inf] for cuts in thresholds]
    table = fit.table(year, pair.items)
    edges = {
        f"{axis}{end}": pl.col(axis).replace_strict(
            dict(enumerate(bound[offset:].tolist(), start=1))
        )
        for axis, bound in zip("xy", bounds, strict=True)
        for end, offset in (("min", 0), ("max", 1))
    }
    return Layers(
        pair,
        # the fixed cuts carry the units, so no base-year circle
        references=pl.DataFrame(schema=PATH),
        contours=contour(
            fit.covariance(year, pair.items, smoothed=False),
            fit.means(year, pair.items),
        ),
        tiles=table.select(**edges, share="share"),
        cuts=pl.DataFrame(
            {
                "axis": [axis for axis, cuts in zip("xy", thresholds) for _ in cuts],
                "value": np.concatenate(thresholds),
            },
            schema=CUT,
        ),
        note=note(vars(fit.estimands(year, pair.items, smoothed=False)), FACTOR_NOTE),
    )


def group_layers(
    fit: LatentFit,
    year: int,
    pair: Pair,
    grouping: str = "party",
) -> Layers:
    """Draw the Within-Group Covariance Around Each Group Mean Over the Total."""
    covariance = fit.covariance(year, pair.items)
    groups = fit.groups(year, pair.items, grouping)
    within = covariance - groups.between
    return Layers(
        pair,
        references=BASE,
        contours=pl.concat(
            [
                contour(covariance),
                *(
                    contour(within, mean, label)
                    for label, mean in zip(groups.labels, groups.means, strict=True)
                ),
            ]
        ),
        points=pl.DataFrame(
            {
                "x": groups.means[:, 0],
                "y": groups.means[:, 1],
                "path": groups.labels,
            },
            schema=PATH,
        ),
        note=note(
            vars(split(covariance, groups.between)),
            SHARE_NOTE,
        ),
    )


def _stack(frames: Iterable[pl.DataFrame], order: pl.Enum) -> pl.DataFrame:
    """Stack One Frame per Panel, Labeled by Panel Title."""
    return pl.concat(
        frame.with_columns(panel=pl.lit(title, order))
        for title, frame in zip(order.categories, frames, strict=True)
    )


def _labels(panels: Sequence[Layers], order: pl.Enum, limit: float) -> pl.DataFrame:
    """Place Each Panel's Items, Then Its Values, in Lines Above Its Plot Area."""
    band = BAND * limit
    return pl.DataFrame(
        {
            "panel": [title for title in order.categories for _ in range(2)],
            "label": [line for p in panels for line in (p.pair.comparison, p.note)],
            "y": [limit + 2 * band, limit + band] * len(panels),
        },
        schema_overrides={"panel": order},
    )


def _bubbles(cells: pl.DataFrame) -> list[Any]:
    """Size Cells by Share, on One Scale Across Panels."""
    return [
        pn.geom_point(pn.aes(size="share"), data=cells, **CELLS),
        pn.scale_size_area(
            max_size=MAX_BUBBLE,
            limits=(0, cells.select(pl.max("share")).item()),
            guide=None,
        ),
    ]


def _tiles(tiles: pl.DataFrame, cuts: pl.DataFrame, limit: float) -> list[Any]:
    """Shade Regions by Share Within the Plot Area, Divided by the Cuts."""
    clipped = tiles.with_columns(pl.col("^[xy]m(in|ax)$").clip(-limit, limit))
    return [
        pn.geom_rect(
            pn.aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax", alpha="share"),
            data=clipped,
            inherit_aes=False,
            show_legend=False,
            **TILES,
        ),
        pn.scale_alpha_continuous(
            range=(0, MAX_SHADE),
            limits=(0, tiles.select(pl.max("share")).item()),
        ),
        pn.geom_vline(
            pn.aes(xintercept="value"), data=cuts.filter(axis="x"), **CUT_LINE
        ),
        pn.geom_hline(
            pn.aes(yintercept="value"), data=cuts.filter(axis="y"), **CUT_LINE
        ),
    ]


def draw(panels: Sequence[Layers]) -> pn.ggplot:
    """Facet Panels Side by Side on Common Axes.

    Strips carry the titles, since math in a strip would lose its small caps.
    The items and values sit in a band above each panel's plot area.
    """
    order = pl.Enum([layers.pair.title for layers in panels])
    references = _stack((layers.references for layers in panels), order)
    contours = _stack((layers.contours for layers in panels), order)
    points = _stack((layers.points for layers in panels), order)
    cells = _stack((layers.cells for layers in panels), order)
    tiles = _stack((layers.tiles for layers in panels), order)
    cuts = _stack((layers.cuts for layers in panels), order)
    limit = MARGIN * max(layers.extent for layers in panels)
    names = pl.concat((references, contours))["path"].unique(maintain_order=True)
    palette = colors(names)
    return (
        pn.ggplot(contours, pn.aes("x", "y"))
        + (_bubbles(cells) if len(cells) else [])
        + (_tiles(tiles, cuts, limit) if len(tiles) else [])
        + pn.geom_path(
            pn.aes(color="path", linetype="path"),
            data=references,
            size=REFERENCE["size"],
            alpha=REFERENCE["alpha"],
        )
        + pn.geom_path(pn.aes(color="path", linetype="path"))
        + pn.geom_point(pn.aes(color="path"), data=points, size=2, show_legend=False)
        + pn.geom_text(
            pn.aes(y="y", label="label"),
            data=_labels(panels, order, limit),
            x=0,
            va="top",
            **LABEL,
        )
        + pn.scale_color_manual(palette, breaks=list(palette))
        + pn.scale_linetype_manual(
            {name: LINETYPES.get(name, "solid") for name in palette},
            breaks=list(palette),
        )
        + pn.facet_wrap("panel", nrow=1)
        + pn.coord_fixed(
            xlim=(-limit, limit),
            ylim=(-limit, limit * (1 + 2 * BAND)),
        )
        + THEME
        + pn.theme(
            axis_line=pn.element_blank(),
            axis_text=pn.element_blank(),
            axis_ticks=pn.element_blank(),
            figure_size=(PANEL_WIDTH * len(panels), FIGURE_HEIGHT),
            plot_margin_bottom=0,
            legend_box_spacing=0,
            legend_key_spacing_x=LEGEND_GAP,
        )
    )


def panels(fit: LatentFit, pairs: Sequence[Pair], layers: Layout) -> pn.ggplot:
    """Draw One Panel per Pair in Its Year, Titled by the Year if Untitled."""
    return draw(
        [
            layers(fit, year, replace(pair, title=pair.title or str(year)))
            for pair, year in ((pair, pair.year(fit)) for pair in pairs)
        ]
    )


def items(pairs: Sequence[Pair]) -> list[str]:
    """List the Items in Order of Appearance."""
    return list(dict.fromkeys(item for pair in pairs for item in pair.listed))

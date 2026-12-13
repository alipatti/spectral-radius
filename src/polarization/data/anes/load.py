from pathlib import Path

import polars as pl

from polarization.data.survey import Survey

from .download import CDF, cached_subset
from .items import FRESH, ITEMS, MODERN, YEAR_CODES


def _tag(name: str, value: pl.Expr) -> pl.Expr:
    return pl.concat_str(pl.lit(name + "="), value)


def _modern_design(year: int, data: pl.DataFrame) -> pl.DataFrame:
    case, *modes, sample, weight, psu, stratum = MODERN[year][1]
    tags = [_tag("sample", pl.col(sample)), _tag("pre", pl.col(modes[0]))]

    if len(modes) == 2:
        tags.append(_tag("post", pl.when(pl.col(modes[1]) > 0).then(pl.col(modes[1]))))

    return data.filter(pl.col(sample).is_in(FRESH[year])).select(
        year=pl.lit(year, pl.Int64),
        respondent_id=case,
        weight=weight,
        stratum=pl.col(stratum).cast(pl.String),
        psu=pl.col(psu).cast(pl.String),
        form=pl.concat_str(tags, separator="|", ignore_nulls=True),
    )


def _response(name: str) -> pl.Expr:
    levels = range(1, len(ITEMS[name].codes) + 1)

    def ordered(codes: tuple[int, ...]) -> pl.Expr:
        return pl.col(name).replace_strict(
            codes, levels, default=None, return_dtype=pl.Int64
        )

    value = ordered(ITEMS[name].codes)

    for (item, year), codes in YEAR_CODES.items():
        if item == name:
            value = (
                pl.when(pl.col("year") == year).then(ordered(codes)).otherwise(value)
            )

    return value.alias(name)


def recode_anes(raw: pl.DataFrame, modern: dict[int, pl.DataFrame]) -> Survey:
    """Recode Cumulative Opinions and Select Fresh Cross-Sections."""
    keys = ["year", "respondent_id"]
    raw = raw.rename({"VCF0004": "year", "VCF0006": "respondent_id"})
    historical = raw.filter((pl.col("year") < 2020) & (pl.col("VCF0016") == 0)).select(
        *keys,
        weight=pl.col("VCF0009z").cast(pl.Float64),
        stratum=pl.lit(None, pl.String),
        psu=pl.lit(None, pl.String),
        form=pl.concat_str(
            _tag("mode", pl.col("VCF0017")),
            _tag(
                "form", pl.when(pl.col("VCF0012").is_in([1, 2])).then(pl.col("VCF0012"))
            ),
            separator="|",
            ignore_nulls=True,
        ).replace("", None),
    )
    years = set(raw["year"])
    designs = [_modern_design(y, modern[y]) for y in MODERN if y in years]
    respondents = (
        pl.concat([historical, *designs])
        .filter(pl.col("weight") > 0)
        .join(
            raw.select(keys),
            on=keys,
            how="semi",
            validate="m:m",
        )
    )
    sample = raw.join(respondents.select(keys), on=keys, how="semi", validate="m:m")
    names = [name for name in ITEMS if name in raw.columns]
    rows = [
        (y, name, len(i.codes), i.label, None, i.topic)
        for name, i in ITEMS.items()
        if name in names
        for y in i.years
        if y in years
    ]
    items = pl.DataFrame(
        rows,
        schema={
            "year": pl.Int64,
            "item": pl.String,
            "n_categories": pl.Int64,
            "label": pl.String,
            "text": pl.String,
            "topic": pl.String,
        },
        orient="row",
    )
    responses = (
        sample.lazy()
        .select(*keys, *(_response(name) for name in names))
        .unpivot(index=keys, variable_name="item", value_name="response")
        .drop_nulls("response")
        .collect()
    )
    return Survey(respondents, items, responses)


def load_anes(cache_dir: Path = Path("data/anes")) -> Survey:
    """Load the ANES Cumulative Cross-Sections Through 2024."""
    return recode_anes(
        cached_subset(cache_dir, CDF),
        {y: cached_subset(cache_dir, study) for y, (study, _) in MODERN.items()},
    )

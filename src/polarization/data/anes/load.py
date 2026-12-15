from pathlib import Path

import polars as pl

from polarization.data.fielding import fielded_items
from polarization.data.survey import Survey, recode_groups

from .download import CDF, cached_ddi, cached_subset
from .items import CURATION, FRESH, HISTORICAL, MODERN, item_metadata

# raw codes for each cut. leaners count as partisans, and unlisted codes are missing.
# the cdf's 7-point party id copies the summary variable of every study, including
# V201231x in 2020 and V241227x in 2024. its code 0 pools don't know, refusal, and
# apolitical answers, and non-leaning respondents who first name another party or no
# preference fall in code 4, so no ANES respondent is in the Other group.
CUT_CODES = {
    "party": (
        "VCF0301",
        {
            **dict.fromkeys(range(1, 4), "Democrat"),
            4: "Independent",
            **dict.fromkeys(range(5, 8), "Republican"),
        },
    ),
}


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


def _historical_design(
    year: int, data: pl.DataFrame, people: pl.DataFrame
) -> pl.DataFrame:
    """Match the Study's Public Variance Units to Fresh Cumulative Cases."""
    columns = HISTORICAL[year][1]
    case = pl.col(columns[0])

    if year in (1996, 2004):
        # the final digit of the sampling error code identifies the half-sample.
        code = pl.col(columns[1])
        stratum, psu = code // 10, code % 10
    elif year == 2012:
        # the web sample is unclustered within stratum 10 (anes 2012 guide, section 7).
        stratum = pl.col("STRATA_FULL")
        psu = pl.when(pl.col("MODE") == 2).then(case).otherwise(pl.col("SAMPLE_FTFPSU"))
    else:
        stratum, psu = pl.col(columns[1]), pl.col(columns[2])

    on = ["respondent_id"]

    if year == 2016:
        # the cdf renumbers each mode in westat id order after the 2018 deletion.
        # independently verify each link with the cdf's three-decimal weight.
        data = data.filter(case != 302252)
        web = case >= 400000
        case = case.rank("dense").over(web).cast(pl.Int64) + web.cast(pl.Int64) * 2000
        data = data.with_columns(
            weight_code=(pl.col("v160101") * 10000).round().cast(pl.Int64) // 10
        )
        people = people.with_columns(
            weight_code=(pl.col("weight") * 1000).round().cast(pl.Int64)
        )
        on.append("weight_code")

    design = data.select(
        case.alias("respondent_id"),
        *on[1:],
        stratum=pl.when(stratum > 0).then(stratum.cast(pl.String)),
        psu=pl.when(psu > 0).then(psu.cast(pl.String)),
    )
    joined = people.join(design, on=on, how="left", validate="1:1")

    # sda suppresses the 2008 strata but releases a scrambled identifier for each psu.
    # todo: add the 2008 strata from the anes errata spreadsheet (behind cloudflare).
    if joined["psu"].null_count() or (year != 2008 and joined["stratum"].null_count()):
        raise ValueError(f"Incomplete ANES Design Match for {year}")

    return joined.select("year", "respondent_id", "weight", "stratum", "psu", "form")


def _response(name: str, codes: list[int]) -> pl.Expr:
    levels = range(1, len(codes) + 1)

    def ordered(codes: list[int]) -> pl.Expr:
        return pl.col(name).replace_strict(
            codes, levels, default=None, return_dtype=pl.Int64
        )

    value = ordered(codes)

    for year, overrides in CURATION[name].get("year_codes", {}).items():
        value = (
            pl.when(pl.col("year") == int(year))
            .then(ordered(overrides))
            .otherwise(value)
        )

    return value.alias(name)


def recode_anes(
    raw: pl.DataFrame,
    modern: dict[int, pl.DataFrame],
    metadata: pl.DataFrame,
) -> Survey:
    """Recode Cumulative Opinions and Select Fresh Cross-Sections."""
    keys = ["year", "respondent_id"]
    raw = raw.rename({"VCF0004": "year", "VCF0006": "respondent_id"})
    historical = raw.filter((pl.col("year") < 2020) & (pl.col("VCF0016") == 0)).select(
        *keys,
        weight=pl.col("VCF0009z").cast(pl.Float64),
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
    unavailable = historical.filter(~pl.col("year").is_in(HISTORICAL.keys())).select(
        *keys,
        "weight",
        stratum=pl.lit(None, pl.String),
        psu=pl.lit(None, pl.String),
        form="form",
    )
    designs = [
        _historical_design(y, modern[y], historical.filter(year=y))
        for y in HISTORICAL
        if y in years
    ]
    designs.extend(_modern_design(y, modern[y]) for y in MODERN if y in years)
    respondents = (
        pl.concat([unavailable, *designs])
        .filter(pl.col("weight") > 0)
        .join(
            raw.select(keys),
            on=keys,
            how="semi",
            validate="m:m",
        )
    )
    sample = raw.join(respondents.select(keys), on=keys, how="semi", validate="m:m")
    items = fielded_items(raw, metadata)
    codes = metadata.filter(pl.col("item").is_in(raw.columns)).select("item", "codes")
    responses = (
        sample.lazy()
        .select(*keys, *(_response(name, levels) for name, levels in codes.iter_rows()))
        .unpivot(index=keys, variable_name="item", value_name="response")
        .drop_nulls("response")
        .collect()
    )
    return Survey(respondents, items, responses, recode_groups(sample, CUT_CODES))


def load_anes(cache_dir: Path = Path("data/anes")) -> Survey:
    """Load the ANES Cumulative Cross-Sections Through 2024."""
    return recode_anes(
        cached_subset(cache_dir, CDF),
        {
            y: cached_subset(cache_dir, study)
            for y, (study, _) in (HISTORICAL | MODERN).items()
        },
        item_metadata(cached_ddi(cache_dir)),
    )

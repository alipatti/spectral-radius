from io import StringIO
from pathlib import Path

import polars as pl

from polarization.data.fielding import fielded_items
from polarization.data.groups import GROUPING
from polarization.data.survey import Groups, Survey

from .download import cached_columns
from .items import item_metadata

# raw codes for each cut. leaners count as partisans, and unlisted codes are missing
CUT_CODES = {
    "party": (
        "partyid",
        {
            **dict.fromkeys(range(3), "Democrat"),
            3: "Independent",
            **dict.fromkeys(range(4, 7), "Republican"),
            7: "Other",
        },
    ),
}


def _groups(raw: pl.DataFrame) -> pl.DataFrame:
    """Map Raw Cut Variables Onto Shared Group Labels."""
    frames = [
        raw.select(
            pl.col("year").cast(pl.Int64),
            respondent_id=pl.col("id").cast(pl.Int64),
            grouping=pl.lit(name, GROUPING),
            group=pl.col(column).replace_strict(
                codes, default=None, return_dtype=pl.String
            ),
        )
        for name, (column, codes) in CUT_CODES.items()
        if column in raw.columns
    ]
    return pl.concat(frames) if frames else Groups.create_empty()


def recode_gss(raw: pl.DataFrame, metadata: pl.DataFrame) -> Survey:
    """Recode Raw GSS Columns Using the 1972–2024 Questionnaire."""
    codes = dict(metadata.select("item", "codes").iter_rows())
    names = [name for name in codes if name in raw.columns]
    weights = [
        pl.when(pl.col(name).is_not_null().all().over("year")).then(pl.col(name))
        for name in ("wtssps", "wtssall", "wtssnr")
        if name in raw.columns
    ]
    versions = [
        pl.concat_str(pl.lit(f"{name}="), pl.col(name))
        for name in ("ballot", "form")
        if name in raw.columns
    ]
    form = (
        pl.concat_str(versions, separator="|", ignore_nulls=True).replace("", None)
        if versions
        else pl.lit(None, pl.String)
    )
    respondents = raw.select(
        pl.col("year").cast(pl.Int64),
        respondent_id=pl.col("id").cast(pl.Int64),
        weight=pl.coalesce(weights).cast(pl.Float64),
        stratum=pl.col("vstrat").cast(pl.String),
        psu=pl.col("vpsu").cast(pl.String),
        form=form,
    )
    items = fielded_items(raw, metadata)
    responses = (
        raw.lazy()
        .select(
            pl.col("year").cast(pl.Int64),
            pl.col("id").cast(pl.Int64).alias("respondent_id"),
            *(
                pl.col(name).replace_strict(
                    codes[name],
                    range(1, len(codes[name]) + 1),
                    default=None,
                    return_dtype=pl.Int64,
                )
                for name in names
            ),
        )
        .unpivot(
            index=["year", "respondent_id"], variable_name="item", value_name="response"
        )
        .drop_nulls("response")
        .collect()
    )
    return Survey(respondents, items, responses, _groups(raw))


def _metadata(parquet: Path) -> pl.DataFrame:
    return item_metadata(
        pl.read_json(StringIO(pl.read_parquet_metadata(parquet)["variables"]))
    )


def load_gss(cache_dir: Path = Path("data/gss")) -> Survey:
    """Load the Cached GSS Cumulative Cross-Section."""
    parquet = cached_columns(cache_dir)
    return recode_gss(pl.read_parquet(parquet), _metadata(parquet))

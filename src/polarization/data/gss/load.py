from pathlib import Path

import polars as pl

from polarization.data.survey import Survey

from .download import cached_columns
from .items import CODES


def recode_gss(raw: pl.DataFrame) -> Survey:
    """Recode Raw GSS Columns Using the 1972–2024 Questionnaire."""
    names = [name for name in CODES if name in raw.columns]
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
    items = (
        pl.read_ndjson(Path(__file__).with_name("questionnaire.jsonl"))
        .filter(pl.col("item").is_in(names))
        .explode("years", empty_as_null=False)
        .filter(pl.col("years").is_in(raw["year"].unique().implode()))
        .select(
            year="years",
            item="item",
            n_categories=pl.col("item").replace_strict(
                {name: len(CODES[name]) for name in names}, return_dtype=pl.Int64
            ),
            label="label",
            text="text",
            topic="topic",
        )
    )
    responses = (
        raw.lazy()
        .select(
            pl.col("year").cast(pl.Int64),
            pl.col("id").cast(pl.Int64).alias("respondent_id"),
            *(
                pl.col(name).replace_strict(
                    CODES[name],
                    range(1, len(CODES[name]) + 1),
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
    return Survey(respondents, items, responses)


def load_gss(cache_dir: Path = Path("data/gss")) -> Survey:
    """Load the Cached GSS Cumulative Cross-Section."""
    return recode_gss(pl.read_parquet(cached_columns(cache_dir)))

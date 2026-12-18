"""European Social Survey, Rounds 1–11, Integrated Files Only.

Set ESS_USER_ID from https://ess.sikt.no/en/api for the first download.
See download.RELEASES for edition DOIs. Use the nominal round start year
even when interviews span years. Exclude separate files such as round 10
self-completion. Country participation and questionnaire context vary.

Keep the original order from strong agreement to strong disagreement
and from allowing many immigrants to allowing none. Shift the three
immigration evaluations from 0–10 to 1–11 (higher is more favorable).
Omit answers outside the substantive codes, including 7/8/9 on the
short scales and 77/88/99 on the long scales.

Use pspwght, which includes design weighting. The additional population
factor in anweight is constant within country and round. Retain design
identifiers where the integrated file supplies them.

ESS ERIC item history and weighting guide
https://www.europeansocialsurvey.org/sites/default/files/2023-07/D11.12-Appendix-2-Item-usage-report-2003-2021.pdf
https://www.europeansocialsurvey.org/sites/default/files/2023-06/ESS_weighting_data_1_1.pdf
"""

from pathlib import Path

import polars as pl

from polarization.data.fielding import fielded_items, recode_responses
from polarization.data.survey import Survey

from .download import cached_rounds

_AGREEMENT = range(1, 6)
_ADMISSION = range(1, 5)
_EVALUATION = range(11)
_ITEMS = {
    "gincdif": (
        "Government should reduce income differences",
        "Redistribution",
        _AGREEMENT,
    ),
    "freehms": (
        "Gay men and lesbians should be free to live as they wish",
        "Civil liberties",
        _AGREEMENT,
    ),
    "imsmetn": (
        "Allow immigrants of the majority race or ethnicity",
        "Immigration",
        _ADMISSION,
    ),
    "imdfetn": (
        "Allow immigrants of a different race or ethnicity",
        "Immigration",
        _ADMISSION,
    ),
    "impcntr": (
        "Allow immigrants from poorer countries outside Europe",
        "Immigration",
        _ADMISSION,
    ),
    "imbgeco": (
        "Immigration is bad or good for the economy",
        "Immigration",
        _EVALUATION,
    ),
    "imueclt": (
        "Immigration undermines or enriches cultural life",
        "Immigration",
        _EVALUATION,
    ),
    "imwbcnt": (
        "Immigration makes the country worse or better to live in",
        "Immigration",
        _EVALUATION,
    ),
}


def _round(path: Path, country: str, year: int) -> pl.LazyFrame:
    frame = pl.scan_parquet(path)
    schema = frame.collect_schema()

    def design(name: str) -> pl.Expr:
        return (
            pl.col(name).cast(pl.String) if name in schema else pl.lit(None, pl.String)
        )

    weight = pl.col("pspwght").cast(pl.Float64)
    return frame.filter(cntry=country).select(
        pl.lit(year, pl.Int64).alias("year"),
        respondent_id=pl.col("idno").cast(pl.Int64),
        weight=weight,
        stratum=design("stratum"),
        psu=design("psu"),
        form=pl.lit(None, pl.String),
        **{name: pl.col(name).cast(pl.Int64) for name in _ITEMS},
    )


def load(country: str, cache_dir: Path = Path("data/ess")) -> Survey:
    """Load One ESS Country by Two-Letter cntry Code, e.g. GB."""
    country = country.strip().upper()

    if len(country) != 2 or not country.isascii() or not country.isalpha():
        raise ValueError("Expected a Two-Letter ESS Country Code")

    paths = cached_rounds(cache_dir)
    raw = pl.concat(
        [_round(path, country, year) for year, path in paths.items()]
    ).collect()

    sample = raw.filter(pl.col("weight").is_finite(), pl.col("weight") > 0)

    if sample.is_empty():
        raise ValueError(f"No Weighted ESS Respondents for {country}")

    metadata = pl.DataFrame(
        [
            (name, label, None, topic, list(codes))
            for name, (label, topic, codes) in _ITEMS.items()
        ],
        schema=["item", "label", "text", "topic", "codes"],
        schema_overrides={"text": pl.String},
        orient="row",
    )
    respondents = sample.drop(*_ITEMS)
    responses = recode_responses(sample, metadata)
    return Survey(respondents, fielded_items(raw, metadata), responses)

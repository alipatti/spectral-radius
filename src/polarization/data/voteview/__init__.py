"""Load One Chamber Across Congresses From Voteview.

Treat the participating members as a census of the chamber.
Use Voteview's Congress-wide rollnumber, which differs from the clerk's
session-specific number. Keep only cast codes 1 (yea) and 6 (nay).
See https://voteview.com/articles/data_help_votes and the companion
data_help_rollcalls, data_help_members, and data_help_parties codebooks.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import polars as pl

from polarization.data.download import fetch
from polarization.data.survey import Survey, design_columns, recode_groups

type Chamber = Literal["House", "Senate"]
_PARTIES = {100: "Democrat", 200: "Republican", 328: "Independent"}


def _verify(path: Path) -> None:
    with path.open("rb") as source:
        if not source.readline().startswith(b"congress,chamber,"):
            raise ValueError(f"Unexpected Voteview File at {path.name}")


def load(
    chamber: Chamber,
    congresses: Iterable[int],
    cache_dir: Path = Path("data/voteview"),
) -> Survey:
    """Stack the Chamber's Contested Rolls by Opening Year."""
    return Survey.stack(
        [_congress(chamber, number, cache_dir) for number in congresses]
    )


def _congress(
    chamber: Chamber,
    congress: int,
    cache_dir: Path,
) -> Survey:
    """Load Contested Rolls With Unit Weight per Participating Member."""
    if chamber not in ("House", "Senate") or congress < 1:
        raise ValueError("Expected House or Senate and a Positive Congress Number")

    prefix = f"{chamber[0]}{congress:03d}"

    tables = {}

    for kind in ("members", "rollcalls", "votes"):
        path = cache_dir / f"{prefix}_{kind}.csv"

        if not path.is_file():
            fetch(
                f"https://voteview.com/static/data/out/{kind}/{path.name}",
                path,
                _verify,
            )

        tables[kind] = pl.scan_csv(path, infer_schema=False, null_values="N/A").filter(
            chamber=chamber, congress=str(congress)
        )

    year = pl.lit(1789 + 2 * (congress - 1), pl.Int64)
    rolls = (
        tables["rollcalls"].with_columns(pl.col("rollnumber").cast(pl.Int64)).collect()
    )
    votes = tables["votes"].select(
        pl.col("rollnumber", "icpsr", "cast_code").cast(pl.Float64).cast(pl.Int64)
    )

    # presidential positions carry the chamber of the vote in the votes file.
    members = tables["members"].select(
        pl.col("icpsr", "party_code").cast(pl.Float64).cast(pl.Int64)
    )
    sample = (
        votes.filter(pl.col("cast_code").is_in([1, 6]))
        .join(members, on="icpsr", how="inner", validate="m:1")
        .filter(pl.col("cast_code").n_unique().over("rollnumber") == 2)
        .collect()
    )

    if sample.is_empty():
        raise ValueError(f"No Contested Roll Calls for {prefix}")

    keys = {"year": year, "respondent_id": pl.col("icpsr")}
    people = sample.select("party_code", **keys).unique().sort("respondent_id")
    respondents = people.select(
        "year",
        "respondent_id",
        weight=pl.lit(1.0),
        **design_columns(),
    )
    groups = recode_groups(people, {"party": ("party_code", _PARTIES)}, default="Other")
    item = pl.format(f"{prefix}_{{}}", "rollnumber")
    items = (
        rolls.filter(
            pl.col("rollnumber").is_in(sample["rollnumber"].unique().implode())
        )
        .sort("rollnumber")
        .select(
            year=year,
            item=item,
            n_categories=pl.lit(2, pl.Int64),
            label=pl.concat_str(
                "date",
                "bill_number",
                "vote_question",
                separator=" — ",
                ignore_nulls=True,
            ),
            text=pl.coalesce("vote_desc", "dtl_desc"),
            topic=pl.lit(None, pl.String),
        )
    )
    responses = sample.select(
        **keys,
        item=item,
        response=pl.col("cast_code").replace_strict(
            {1: 1, 6: 2}, return_dtype=pl.Int64
        ),
    )
    return Survey(respondents, items, responses, groups, census=True)

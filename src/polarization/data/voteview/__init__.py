"""Load One Chamber of One Congress From Voteview.

Treat the participating members as a census of the chamber.
Use Voteview's Congress-wide rollnumber, which differs from the clerk's
session-specific number. Keep only cast codes 1 (yea) and 6 (nay).
See https://voteview.com/articles/data_help_votes and the companion
data_help_rollcalls, data_help_members, and data_help_parties codebooks.
"""

from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import httpx
import polars as pl

from polarization.data.groups import GROUPING
from polarization.data.survey import Survey

type Chamber = Literal["House", "Senate"]
_PARTIES = {100: "Democrat", 200: "Republican", 328: "Independent"}


def _download(path: Path, kind: str) -> None:
    url = f"https://voteview.com/static/data/out/{kind}/{path.name}"
    path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=path.parent) as work:
        temp = Path(work) / path.name

        with httpx.stream(
            "GET",
            url,
            follow_redirects=True,
            timeout=120,
        ) as response:
            response.raise_for_status()

            with temp.open("wb") as output:
                for chunk in response.iter_bytes():
                    output.write(chunk)

        with temp.open("rb") as source:
            header = source.readline()

        if not header.startswith(b"congress,chamber,"):
            raise ValueError(f"Unexpected Voteview File at {url}")

        temp.replace(path)


def load(
    chamber: Chamber,
    congress: int,
    *,
    roll_numbers: Collection[int] | None = None,
    cache_dir: Path = Path("data/voteview"),
) -> Survey:
    """Load Contested Votes for All or Selected Voteview Roll Numbers.

    Use the Congress's opening year and give each participating ICPSR ID
    unit weight. Code yea as 1 and nay as 2. Omit rolls without both votes.
    Keep each chamber and Congress separate, even when roll numbers repeat.
    Reuse cached CSVs until removed, including for an ongoing Congress.
    """
    if chamber not in ("House", "Senate") or congress < 1:
        raise ValueError("Expected House or Senate and a Positive Congress Number")

    prefix = f"{chamber[0]}{congress:03d}"

    def scan(kind: str) -> pl.LazyFrame:
        path = cache_dir / f"{prefix}_{kind}.csv"

        archive = cache_dir / f"HSall_{kind}.csv"

        if archive.is_file():
            path = archive
        elif not path.is_file():
            _download(path, kind)

        return pl.scan_csv(path, infer_schema=False, null_values="N/A").filter(
            chamber=chamber, congress=str(congress)
        )

    return _survey(chamber, congress, scan, roll_numbers)


def history(
    cache_dir: Path = Path("data/voteview"),
) -> Iterator[tuple[Chamber, int, Survey]]:
    """Download the Three Complete Archives and Yield Each Chamber and Congress."""
    tables = {}

    for kind in ("members", "rollcalls", "votes"):
        path = cache_dir / f"HSall_{kind}.csv"

        if not path.exists():
            _download(path, kind)

        data = (
            pl.scan_csv(path, infer_schema=False, null_values="N/A")
            .filter(pl.col("chamber").is_in(["House", "Senate"]))
            .with_columns(pl.col("congress").cast(pl.Int64))
        )

        if kind == "votes":
            data = data.filter(pl.col("cast_code").is_in(["1", "6"])).select(
                "chamber",
                "congress",
                pl.col("rollnumber", "icpsr", "cast_code")
                .cast(pl.Float64)
                .cast(pl.Int32),
            )

        tables[kind] = data.collect().partition_by(
            "chamber", "congress", as_dict=True, include_key=False
        )

    for key in sorted(tables["rollcalls"], key=lambda k: (-k[1], k[0])):
        chamber, congress = key
        frames = {kind: table[key].lazy() for kind, table in tables.items()}
        yield chamber, congress, _survey(chamber, congress, frames.__getitem__, None)


def _survey(
    chamber: Chamber,
    congress: int,
    scan: Callable[[str], pl.LazyFrame],
    roll_numbers: Collection[int] | None,
) -> Survey:
    prefix = f"{chamber[0]}{congress:03d}"
    year = pl.lit(1789 + 2 * (congress - 1), pl.Int64)
    rolls = (
        scan("rollcalls").with_columns(pl.col("rollnumber").cast(pl.Int64)).collect()
    )
    votes = scan("votes").select(
        pl.col("rollnumber", "icpsr", "cast_code").cast(pl.Float64).cast(pl.Int64)
    )

    if roll_numbers is not None:
        unknown = set(roll_numbers).difference(rolls["rollnumber"])

        if unknown:
            raise ValueError(
                f"Unknown Voteview Roll Numbers for {prefix}: {sorted(unknown)}"
            )

        votes = votes.filter(pl.col("rollnumber").is_in(list(roll_numbers)))

    # presidential positions carry the chamber of the vote in the votes file.
    members = scan("members").select(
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

    people = sample.select("icpsr", "party_code").unique().sort("icpsr")
    keys = {"year": year, "respondent_id": pl.col("icpsr")}
    respondents = people.select(
        **keys,
        weight=pl.lit(1.0),
        stratum=pl.lit(None, pl.String),
        psu=pl.lit(None, pl.String),
        form=pl.lit(None, pl.String),
    )
    party = pl.col("party_code")
    groups = people.select(
        **keys,
        grouping=pl.lit("party", GROUPING),
        group=pl.when(party.is_not_null()).then(
            party.replace_strict(_PARTIES, default="Other")
        ),
    )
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

"""Extend Dagonel's Policy Items With Annual CES Common Content.

Use the 2022, 2023, and 2024 questionnaires and guides at Harvard Dataverse
(doi:10.7910/DVN/PR4L8P, JQJTCC, and X11EP6 respectively).
Keep the original response order, including unchecked military options (2).
"""

from pathlib import Path

import polars as pl

_NAMES = {
    2022: "CCES22_Common_OUTPUT_vv_topost.csv",
    2023: "CCES23_Common_OUTPUT.tab",
    2024: "CCES24_Common_OUTPUT_vv_topost_final.csv",
}
FILES: dict[str, tuple[int, str]] = {
    _NAMES[2022]: (
        10140882,
        "dcdaeba631e0bdf50f3d7dcf4dcde7cc980e4281ff5dab87efcaa7353ca089bc",
    ),
    _NAMES[2023]: (
        10164312,
        "2960f7e89954139797d4903448a5742c8f06cbd364490c17a469432534a9a0a8",
    ),
    _NAMES[2024]: (
        12050325,
        "8a5e9fbc982961ad910bad9aed8d521fa0a85e85cded43fb308cce0ab22ba5d9",
    ),
}

_POST = {
    "420_1": "military_oil",
    "420_2": "military_terroristcamp",
    "420_3": "military_genocide",
    "420_4": "military_democracy",
    "420_5": "military_protectallies",
    "420_6": "military_helpun",
    "443_1": "spending_welfare",
    "443_2": "spending_healthcare",
    "443_3": "spending_education",
    "443_4": "spending_police",
    "443_5": "spending_infrastructure",
}
_SHARED = {
    "321a": "guns_assaultban",
    "321b": "guns_permits",
    "321c": "guns_bgchecks",
    "323a": "immig_legalize",
    "323b": "immig_border",
    "323c": "immig_wall",
    "324a": "abortion_always",
    "324b": "abortion_conditional",
    "324c": "abortion_prohibition",
    "326a": "enviro_carbon",
    "326c": "enviro_airwateracts",
    "328d": "healthcare_aca",
}
_ITEMS = {
    2022: {
        "327a": "healthcare_medicare",
        "327c": "healthcare_aca",
        "330a": "guns_names",
        "330b": "guns_assaultban",
        "330c": "guns_permits",
        "331a": "immig_legalize",
        "331b": "immig_border",
        "331c": "immig_reduce",
        "331d": "immig_wall",
        "332a": "abortion_always",
        "332b": "abortion_conditional",
        "332c": "abortion_20weeks",
        "332d": "abortion_coverage",
        "332e": "abortion_expenditures",
        "332f": "abortion_prohibition",
        "333": "enviro_scale",
        "333a": "enviro_carbon",
        "333b": "enviro_renewable",
        "333c": "enviro_airwateracts",
        "333d": "enviro_mpg_raise",
        **_POST,
    },
    2023: {**_SHARED, "326b": "enviro_renewable"},
    # 2024 specifies 20% renewable electricity and drops the state and price clauses.
    2024: {**_SHARED, "326b": "enviro_renewable_20pct", **_POST},
}


def _scan(paths: dict[str, Path], year: int) -> pl.LazyFrame:
    path = paths[_NAMES[year]]

    if year == 2023:
        # literal quotes in free text can swallow rows. ids use scientific notation.
        raw = pl.scan_csv(path, separator="\t", quote_char=None)
    else:
        raw = pl.scan_csv(path, null_values="NA")

    return raw.with_columns(
        year=pl.lit(year, pl.Int64),
        case_id=pl.col("caseid").cast(pl.Int64),
    )


def annual(paths: dict[str, Path]) -> pl.LazyFrame:
    """Stack Annual Policy Responses and Leave Unasked Items Null."""
    frames = []

    for year, items in _ITEMS.items():
        responses = {
            item: pl.col(f"CC{year % 100}_{code}").cast(pl.Int64)
            for code, item in items.items()
        }
        frame = _scan(paths, year).select("year", "case_id", **responses)

        if year == 2023:
            # dataverse labels 8 as skipped and 9 as not asked.
            frame = frame.with_columns(pl.col(list(responses)).replace([8, 9], None))

        frames.append(frame)

    return pl.concat(frames, how="diagonal")


def post_weights(paths: dict[str, Path]) -> pl.LazyFrame:
    """Read Annual Adult Post-Election Weights, Absent From Common in 2024."""
    return pl.concat(
        _scan(paths, year).select("year", "case_id", weight_post="commonpostweight")
        for year in (2022, 2024)
    )

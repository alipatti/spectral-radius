"""Name Every Respondent Cut and the Groups It Can Take.

Sources map their raw variables onto these labels. A null group marks a
respondent whose answer is missing, so estimators can keep them as their own
group and check that they don't drive the results.
"""

import polars as pl

CUTS: dict[str, pl.Enum] = {
    "party": pl.Enum(["Democrat", "Independent", "Republican", "Other"]),
}

GROUPING = pl.Enum(list(CUTS))


def labels() -> pl.DataFrame:
    """List Every Valid Grouping and Group Pair."""
    return pl.DataFrame(
        [(name, group) for name, enum in CUTS.items() for group in enum.categories],
        schema={"grouping": GROUPING, "group": pl.String},
        orient="row",
    )

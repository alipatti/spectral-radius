"""Load Repeated CES Policy Questions.

Join Angelo Dagonel's Cumulative CES Policy Preferences, V3
(https://doi.org/10.7910/DVN/OSXDQO, guide §§4–5) and subsequent annual
files to Shiro Kuriwaki's Cumulative CES Common Content, V12
(https://doi.org/10.7910/DVN/II2DB6) by year and case ID.

Use annual weights unless the selected battery needs the post-election
sample in a given year. Count pid7 leaners as partisans, 4 as independent,
and uncertain or missing answers as unassigned.
"""

import warnings
from collections.abc import Collection
from pathlib import Path

import polars as pl

from polarization.data.fielding import fielded_items, recode_responses
from polarization.data.survey import Survey, recode_groups

from .annual import FILES as ANNUAL_FILES
from .annual import annual as annual_policy
from .annual import post_weights
from .download import COMMON, POLICY, cached_file
from .items import item_metadata, split_versions

_PARTY = {
    **dict.fromkeys(range(1, 4), "Democrat"),
    4: "Independent",
    **dict.fromkeys(range(5, 8), "Republican"),
}
_KEYS = ["year", "case_id"]
# unmatched keys in the two pinned cumulative releases, checked in both directions
_COMMON_ONLY = {(2011, 129587960)}
_POLICY_ONLY = {(2007, 13539), (2011, 130918481)}


def cumulative_policy(cache_dir: Path = Path("data/ces")) -> pl.LazyFrame:
    """Read All 54 Original Variables, Including the Two Nominal Budget Choices."""
    return pl.scan_csv(
        cached_file(cache_dir, POLICY),
        separator="\t",
        infer_schema=False,
    ).select(
        pl.col("year").cast(pl.Float64).cast(pl.Int64),
        pl.col("case_id").cast(pl.Int64),
        pl.exclude(_KEYS).cast(pl.Float64).cast(pl.Int64),
    )


def _link(policy: pl.LazyFrame, common: pl.LazyFrame) -> pl.DataFrame:
    """Require Unique, Matched Keys Before Selecting the Analysis Sample."""
    people = common.select(
        pl.col("year", "case_id").cast(pl.Int64),
        "weight",
        "weight_post",
        "tookpost",
        "pid7",
        in_common=pl.lit(True),
    )
    linked = people.join(
        policy.with_columns(in_policy=pl.lit(True)),
        on=_KEYS,
        how="full",
        coalesce=True,
        validate="1:1",
    ).collect()

    for flag, known in (("in_policy", _COMMON_ONLY), ("in_common", _POLICY_ONLY)):
        missing = linked.filter(pl.col(flag).is_null()).select(_KEYS)
        unexpected = set(missing.iter_rows()) - known

        if unexpected:
            raise ValueError(
                f"Unmatched CES Respondents (year, case_id): {sorted(unexpected)[:5]}"
            )

    return linked.filter("in_common", "in_policy").drop("in_common", "in_policy")


def _recode(
    policy: pl.LazyFrame,
    common: pl.LazyFrame,
    post_years: Collection[int] = (),
) -> Survey:
    metadata = item_metadata()
    raw = _link(policy, common)
    items = fielded_items(raw, metadata)
    post = pl.col("year").is_in(list(post_years))
    use_post = post & pl.col("weight_post").is_not_null().any().over("year")
    weight = pl.when(use_post).then("weight_post").otherwise("weight")
    sample = (
        raw.rename({"case_id": "respondent_id"})
        .filter(~post | (pl.col("tookpost") == 1))
        .with_columns(weight=weight.cast(pl.Float64))
        .filter(pl.col("weight").is_finite(), pl.col("weight") > 0)
    )
    respondents = sample.select(
        "year",
        "respondent_id",
        "weight",
        stratum=pl.lit(None, pl.String),
        psu=pl.lit(None, pl.String),
        form=pl.lit(None, pl.String),
    )
    responses = recode_responses(sample, metadata)
    groups = recode_groups(sample, {"party": ("pid7", _PARTY)})
    return Survey(respondents, items, responses, groups)


def load(
    cache_dir: Path = Path("data/ces"),
    *,
    post_years: Collection[int] = (),
) -> Survey:
    """Load All Ordered Item-Years, Optionally Restricting Selected Waves to Reinterviews."""
    cumulative = split_versions(cumulative_policy(cache_dir))
    paths = {name: cached_file(cache_dir, name) for name in ANNUAL_FILES}
    policy = pl.concat(
        [cumulative, annual_policy(paths)],
        how="diagonal",
    )
    common = pl.scan_ipc(cached_file(cache_dir, COMMON)).filter(pl.col("year") <= 2024)

    if 2024 in post_years:
        # the cumulative release lacks the 2024 post-election weight
        supplemental = post_weights(paths).filter(year=2024)
        common = (
            common.with_columns(pl.col("year", "case_id").cast(pl.Int64))
            .join(supplemental, on=_KEYS, how="left", validate="1:1")
            .with_columns(weight_post=pl.coalesce("weight_post", "weight_post_right"))
        )

    # read haven-labelled variables as their underlying numeric codes
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Extension type 'arrow.r.vctrs' is not registered"
        )
        return _recode(policy, common, post_years)

"""Check the Default Correction Against the Jackknife and a Label-Shuffling Null.

Both checks fit the cached real surveys, so they skip when a cache is missing.
The jackknife fit refits every replicate and is stored in the fit cache. Print
the tables for both sources with

    uv run python tests/end_to_end/test_real_data.py
"""

from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from polarization.cache import cached_fit
from polarization.data.anes.download import DIGESTS
from polarization.data.survey import Survey
from polarization.estimators.correction import Correction
from polarization.estimators.groups import fit_groups
from polarization.estimators.two_stage import TwoStageFit
from polarization.reporting import estimand_draws, group_draws
from polarization.sources import Source, load_source
from polarization.specification import prepare

pytestmark = pytest.mark.slow

CACHED: dict[Source, list[Path]] = {
    "gss": [Path("data/gss/gss7224_r3a_opinions.parquet")],
    "anes": [Path("data/anes") / name for name in DIGESTS],
}
DRAWS = 4000
SHUFFLES = 19

# z is the jackknife's median less the default's over the default's posterior
# sd, by year. these bands were set against the one-step bootstrap, when gss
# gave mean |z| of at most 0.16 (fixed-binary norm) and a largest |z| of 0.38
# (alignment) and anes 0.05 and 0.12. against the iterated bootstrap, gss
# gives 0.16 (fixed-binary norm) and 0.46 (alignment) and anes 0.05 and 0.13.
# the bands leave room for monte carlo error in the medians, about 0.03 sd,
# and for a third of a sd in one year
MEAN_TOLERANCE = 0.2
MAX_TOLERANCE = 0.6

# shuffled between shares, in posterior sds of the shuffled fits. the squared
# between norm is quartic in the group means. the one-step bootstrap is exact
# only for quadratics, and for f = d^4 at d = 0 with noise variance v it
# leaves -6 v^2: gss sat at -1.05 and anes at -0.73 under it. the iterated
# bootstrap is exact through quartics and gives -0.18 and -0.00, against
# +0.61 and +0.40 with no correction. the band excludes all four of those
# values. the share is a ratio, not a polynomial, which may leave
# the small gss residual
NULL_BAND = (-0.35, 0.35)


@cache
def summaries(source: Source, correction: Correction) -> pl.DataFrame:
    """Fit One Source Under One Correction and Summarize Each Estimand-Year."""
    sample = load_source(source)
    survey, spec = sample.survey, sample.baseline
    rng = np.random.default_rng(1988)
    fit, groups = cached_fit(source, survey, replace(spec, correction=correction), rng)
    draws = pl.concat(
        [
            estimand_draws(fit, rng, DRAWS).with_columns(grouping=pl.lit("all")),
            group_draws(fit, groups, rng, DRAWS),
        ],
        how="diagonal",
    )
    value = pl.col("value")
    return draws.group_by("grouping", "year", "estimand").agg(
        p50=value.median(), mean=value.mean(), sd=value.std()
    )


def agreement(source: Source) -> pl.DataFrame:
    """Standardize the Jackknife's Medians Against the Default's by Year.

    Years whose value normalization fixes, such as the base year's trace and
    reinforcement, have no spread and are left out.
    """
    keys = ["grouping", "year", "estimand"]
    return (
        summaries(source, "iterated")
        .join(
            summaries(source, "jackknife"),
            on=keys,
            suffix="_jackknife",
            validate="1:1",
        )
        .filter(pl.col("sd") > 1e-9 * pl.col("p50").abs())
        .with_columns(z=(pl.col("p50_jackknife") - pl.col("p50")) / pl.col("sd"))
        .sort(keys)
    )


def agreement_table(source: Source) -> pl.DataFrame:
    z = pl.col("z")
    return (
        agreement(source)
        .group_by("grouping", "estimand")
        .agg(
            mean_z=z.mean(),
            mean_abs_z=z.abs().mean(),
            max_abs_z=z.abs().max(),
            years=pl.len(),
        )
        .sort("grouping", "estimand")
    )


@cache
def headline(source: Source) -> tuple[TwoStageFit, Survey]:
    """Fit the Default Correction and Prepare the Survey Its Groups Use."""
    sample = load_source(source)
    survey, spec = sample.survey, sample.baseline
    fit, _ = cached_fit(source, survey, spec, np.random.default_rng(1988))
    return fit, prepare(survey, spec)


def between_share(source: Source, seed: int | None) -> tuple[float, float]:
    """Average the Party Between Share and Its SD Over Years, Shuffled by Seed.

    Shuffling party labels within each year breaks any link between party and
    opinion, so the corrected between share should center on zero.
    """
    fit, prepared = headline(source)

    if seed is not None:
        group = pl.col("group").shuffle(seed).over("grouping", "year")
        prepared = replace(prepared, groups=prepared.groups.with_columns(group))

    groups = {"party": fit_groups(prepared, fit.first_stage, "party")}
    draws = group_draws(fit, groups, np.random.default_rng(1988), 1000)
    value = pl.col("value")
    summary = (
        draws.filter(estimand="between_share")
        .group_by("year")
        .agg(mean=value.mean(), sd=value.std())
        .select(pl.col("mean", "sd").mean())
    )
    return summary.row(0)


@cache
def null(source: Source) -> tuple[float, np.ndarray, float]:
    """Give the Real Between Share, the Shuffled Ones, and the Shuffled SD."""
    shuffled = np.array([between_share(source, seed) for seed in range(SHUFFLES)])
    return between_share(source, None)[0], shuffled[:, 0], shuffled[:, 1].mean()


@pytest.fixture(params=list(CACHED))
def source(request: pytest.FixtureRequest) -> Source:
    if not all(path.is_file() for path in CACHED[request.param]):
        pytest.skip(f"{request.param.upper()} Is Not Cached")

    return request.param


def test_corrections_agree(source: Source) -> None:
    """Keep the Jackknife Within Tolerance of the Default for Every Estimand."""
    table = agreement_table(source)
    assert (table["mean_abs_z"] <= MEAN_TOLERANCE).all(), table
    assert (table["max_abs_z"] <= MAX_TOLERANCE).all(), table


def test_shuffled_party_has_no_between_share(source: Source) -> None:
    """Keep the Shuffled Between Share Near Zero, Far Below the Real One.

    The shuffles share the first stage, so they barely differ from each other,
    and their mean is judged in posterior sds, as in the recovery suite.
    """
    real, shuffled, sd = null(source)
    p_value = (1 + (shuffled >= real).sum()) / (1 + SHUFFLES)
    low, high = NULL_BAND
    assert low < shuffled.mean() / sd < high
    assert p_value <= 0.05


if __name__ == "__main__":
    pl.Config.set_tbl_rows(-1)
    pl.Config.set_float_precision(3)

    for name in CACHED:
        real, shuffled, sd = null(name)
        p_value = (1 + (shuffled >= real).sum()) / (1 + SHUFFLES)
        print(name, agreement_table(name), sep="\n")
        print(
            f"between share: real {real:.5f}, shuffled mean {shuffled.mean():.6f} "
            f"({shuffled.mean() / sd:.3f} posterior sd; spread across "
            f"{SHUFFLES} shuffles {shuffled.std(ddof=1):.2e}), p = {p_value:.3f}"
        )

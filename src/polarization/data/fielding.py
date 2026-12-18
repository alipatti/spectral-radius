from collections.abc import Callable, Iterable, Sequence

import polars as pl


def ordered_items(
    items: Iterable[tuple[str, str, str, Sequence[int]]],
) -> pl.DataFrame:
    """List Ordered Questions and Their Substantive Response Codes."""
    return pl.DataFrame(
        [
            (name, label, None, topic, list(codes))
            for name, label, topic, codes in items
        ],
        schema=["item", "label", "text", "topic", "codes"],
        schema_overrides={"text": pl.String},
        orient="row",
    )


def fielded_items(raw: pl.DataFrame, metadata: pl.DataFrame) -> pl.DataFrame:
    """Identify Fielded Years Before Excluding Residual Answers or Respondents."""
    names = [name for name in metadata["item"] if name in raw.columns]
    fielded = (
        raw.group_by("year")
        .agg(pl.col(names).is_not_null().any())
        .sort("year")
        .unpivot(index="year", variable_name="item")
        .filter("value")
        .select(pl.col("year").cast(pl.Int64), "item")
    )
    return fielded.join(
        metadata, on="item", validate="m:1", maintain_order="left"
    ).select(
        "year",
        "item",
        pl.col("codes").list.len().cast(pl.Int64).alias("n_categories"),
        "label",
        "text",
        "topic",
    )


def ordered_response(name: str, codes: list[int]) -> pl.Expr:
    """Number Substantive Answers in Codebook Order Starting at One."""
    return pl.col(name).replace_strict(
        codes,
        range(1, len(codes) + 1),
        default=None,
        return_dtype=pl.Int64,
    )


def recode_responses(
    sample: pl.DataFrame,
    metadata: pl.DataFrame,
    recode: Callable[[str, list[int]], pl.Expr] = ordered_response,
) -> pl.DataFrame:
    """Stack the Selected Respondents' Valid Answers to Available Questions."""
    keys = ["year", "respondent_id"]
    codes = metadata.filter(pl.col("item").is_in(sample.columns)).select(
        "item", "codes"
    )
    return (
        sample.lazy()
        .select(*keys, *(recode(name, levels) for name, levels in codes.iter_rows()))
        .unpivot(index=keys, variable_name="item", value_name="response")
        .drop_nulls("response")
        .collect()
    )

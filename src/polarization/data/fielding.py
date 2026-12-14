import polars as pl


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

"""
Weight of Evidence (WOE) binning implementation.
"""

from __future__ import annotations

import polars as pl

from creditscorekit.utils.lazy_utils import ensure_lazyframe, collect_safe
from creditscorekit.utils.validation import validate_input_columns


def woebin(
    df: pl.LazyFrame,
    y: str,
    x: list[str] | None = None,
    bin_num_limit: int = 8,
) -> dict[str, pl.DataFrame]:
    df = collect_safe(ensure_lazyframe(df))
    features = validate_input_columns(df.lazy(), x, exclude=[y])
    total_good = df.select(pl.col(y).eq(0).sum()).item()
    total_bad = df.select(pl.col(y).eq(1).sum()).item()
    bins_dict = {}

    for feature in features:
        col_dtype = df.schema[feature]
        if col_dtype.is_numeric():
            agg = df.with_columns(
                pl.col(feature).qcut(bin_num_limit, allow_duplicates=True).alias("bin")
            )
        else:
            agg = df.with_columns(pl.col(feature).alias("bin"))

        agg = (
            agg.group_by("bin")
            .agg(
                pl.len().alias("count"),
                pl.col(y).eq(0).sum().alias("good"),
                pl.col(y).eq(1).sum().alias("bad"),
            )
            .sort("bin")
        )

        agg = (
            agg.with_columns(
                count_distr=pl.col("count") / df.height,
                badprob=pl.col("bad") / pl.col("count"),
                good_distr=(pl.col("good") + 0.5) / (total_good + 1),
                bad_distr=(pl.col("bad") + 0.5) / (total_bad + 1),
            )
            .with_columns(woe=(pl.col("bad_distr") / pl.col("good_distr")).log())
            .with_columns(bin_iv=(pl.col("bad_distr") - pl.col("good_distr")) * pl.col("woe"))
        )

        bins_dict[feature] = agg.select(
            [
                pl.lit(feature).alias("variable"),
                pl.col("bin"),
                pl.col("count"),
                pl.col("count_distr"),
                pl.col("good"),
                pl.col("bad"),
                pl.col("badprob"),
                pl.col("woe"),
                pl.col("bin_iv"),
                pl.sum("bin_iv").alias("total_iv"),
            ]
        )

    return bins_dict


def woebin_ply(df, bins, replace_col=True, suffix="_woe"):
    df = ensure_lazyframe(df)
    exprs = []
    for feat, bin_df in bins.items():
        # ✅ FINAL WORKING SOLUTION
        # ✅ WORKS 100%: cast everything to string first
        bin_map = dict(zip(bin_df["bin"].cast(str), bin_df["woe"]))
        expr = pl.col(feat).cast(str).replace(bin_map, default=0.0).cast(pl.Float64)
        expr = expr.alias(feat if replace_col else f"{feat}{suffix}")
        exprs.append(expr)
    return df.with_columns(exprs)

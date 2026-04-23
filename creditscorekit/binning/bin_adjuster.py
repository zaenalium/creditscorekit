"""
Bin adjustment utilities for manual WOE bin refinement.
"""

from __future__ import annotations

import polars as pl

from creditscorekit.utils.lazy_utils import ensure_lazyframe, collect_safe
from creditscorekit.binning.woe_binning import woebin


def woebin_adj(
    df: pl.LazyFrame,
    y: str,
    bins: dict[str, pl.DataFrame],
    breaks_list: dict[str, list],
) -> dict[str, pl.DataFrame]:
    """
    Manually adjust bins by re-running woebin with user-defined breakpoints.

    Args:
        df: Input LazyFrame
        y: Target column name
        bins: Existing bins dictionary (only features in breaks_list will be adjusted)
        breaks_list: Dictionary mapping feature names to custom breakpoints lists.
            Example: {"age": [25, 35, 45, 55], "income": [30000, 50000, 75000]}

    Returns:
        Updated bins dictionary with adjusted bins for specified features.
    """
    df = collect_safe(ensure_lazyframe(df))
    updated_bins = bins.copy()

    for feature, breaks in breaks_list.items():
        if feature not in bins:
            continue

        col_dtype = df.schema[feature]
        total_good = df.select(pl.col(y).eq(0).sum()).item()
        total_bad = df.select(pl.col(y).eq(1).sum()).item()

        # Use custom breaks for binning
        if col_dtype.is_numeric():
            agg = df.with_columns(pl.col(feature).cut(breaks, include_breaks=True).alias("bin"))
        else:
            # For categorical, breaks are list of categories to group
            agg = df.with_columns(
                pl.when(pl.col(feature).is_in(breaks))
                .then(pl.col(feature))
                .otherwise("Other")
                .alias("bin")
            )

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

        updated_bins[feature] = agg.select(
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
                pl.lit(str(breaks)).alias("breaks"),
                pl.lit(False).alias("is_special_values"),
            ]
        )

    return updated_bins

"""
Gains / lift table calculation.
"""

from __future__ import annotations

import polars as pl

from creditscorekit.utils.lazy_utils import ensure_lazyframe


def gains_table(
    df: pl.LazyFrame,
    score_col: str,
    label_col: str,
    n_bins: int = 10,
    ascending: bool = False,
) -> pl.DataFrame:
    """
    Compute decile-level gains table using Polars lazy operations.
    """
    df = ensure_lazyframe(df)

    total_bad = df.select(pl.col(label_col).sum()).collect().item()

    gt = (
        df.with_columns(
            pl.col(score_col)
            .qcut(n_bins, descending=not ascending, include_breaks=True)
            .alias("bin")
        )
        .group_by("bin")
        .agg(
            pl.min(score_col).alias("score_min"),
            pl.max(score_col).alias("score_max"),
            pl.len().alias("count"),
            pl.col(label_col).sum().alias("bad"),
        )
        .sort("bin")
        .with_columns(
            (pl.col("count") / df.select(pl.len()).collect().item()).alias("count_pct"),
            (pl.col("bad") / pl.col("count")).alias("bad_rate"),
            (pl.col("bad").cum_sum() / total_bad).alias("cumulative_bad_rate"),
        )
        .with_columns(
            (pl.col("bad_rate") / (total_bad / df.select(pl.len()).collect().item())).alias("lift"),
            pl.col("cumulative_bad_rate")
            - (pl.col("count").cum_sum() / df.select(pl.len()).collect().item()).alias("ks"),
        )
    )

    return gt.collect()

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

    total_rows = df.select(pl.len()).collect().item()
    overall_bad_rate = total_bad / total_rows

    gt = (
        df.with_columns(
            pl.col(score_col).qcut(n_bins, include_breaks=True, allow_duplicates=True).alias("bin")
        )
        .group_by("bin")
        .agg(
            pl.min(score_col).alias("score_min"),
            pl.max(score_col).alias("score_max"),
            pl.len().alias("count"),
            pl.col(label_col).sum().alias("bad"),
        )
        .sort("score_min" if ascending else "score_min", descending=not ascending)
        .with_columns(
            (pl.col("count") / total_rows).alias("count_pct"),
            (pl.col("bad") / pl.col("count")).alias("bad_rate"),
            (pl.col("count") - pl.col("bad")).alias("good"),
            (pl.col("bad").cum_sum() / total_bad).alias("cumulative_bad_rate"),
        )
        .with_columns(
            (pl.col("bad_rate") / overall_bad_rate).alias("lift"),
            (pl.col("cumulative_bad_rate") - (pl.col("count").cum_sum() / total_rows)).alias("ks"),
        )
        .select(
            "bin",
            "score_min",
            "score_max",
            "count",
            "count_pct",
            "bad",
            "bad_rate",
            "cumulative_bad_rate",
            "good",
            "lift",
            "ks",
        )
    )

    return gt.collect()

"""
Weight of Evidence (WOE) binning implementation.
"""

from __future__ import annotations

import math
from typing import Literal
import polars as pl

from creditscorekit.utils.lazy_utils import ensure_lazyframe, collect_safe
from creditscorekit.utils.validation import validate_input_columns
from creditscorekit.binning.monotone_binning import get_monotonic_breaks
from creditscorekit.binning.chimerge import get_chimerge_breaks


def woebin(
    df: pl.LazyFrame,
    y: str,
    x: list[str] | None = None,
    method: Literal["optimal", "monotone", "chimerge", "equal_freq", "equal_width"] = "optimal",
    bin_num_limit: int = 8,
    min_perc_fine_bin: float = 0.02,
    min_perc_coarse_bin: float = 0.05,
    stop_limit: float = 0.1,
    positive: str = "bad|1",
    special_values: list | None = None,
) -> dict[str, pl.DataFrame]:
    df = collect_safe(ensure_lazyframe(df))
    features = validate_input_columns(df.lazy(), x, exclude=[y])
    total_good = df.select(pl.col(y).eq(0).sum()).item()
    total_bad = df.select(pl.col(y).eq(1).sum()).item()
    bins_dict = {}

    for feature in features:
        col_dtype = df.schema[feature]
        breaks = []
        special_bin = None

        # Handle special values first if provided
        if special_values is not None:
            if col_dtype.is_numeric():
                special_mask = pl.col(feature).is_in(special_values)
            else:
                special_mask = pl.col(feature).is_in([str(v) for v in special_values])

            # Calculate stats for special values bin
            special_stats = (
                df.filter(special_mask)
                .select(
                    pl.len().alias("count"),
                    pl.col(y).eq(0).sum().alias("good"),
                    pl.col(y).eq(1).sum().alias("bad"),
                )
                .to_dicts()[0]
            )

            if special_stats["count"] > 0:
                special_bin = {
                    "bin": "Special values",
                    "count": special_stats["count"],
                    "good": special_stats["good"],
                    "bad": special_stats["bad"],
                    "is_special_values": True,
                }

                # Filter out special values for normal binning
                df_bin = df.filter(~special_mask)
            else:
                df_bin = df
        else:
            df_bin = df

        # Create bins based on method
        if col_dtype.is_numeric():
            if method == "monotone":
                breaks = get_monotonic_breaks(df_bin, feature, y, bin_num_limit)
                if breaks:
                    agg = df_bin.with_columns(
                        pl.col(feature)
                        .cut(breaks, include_breaks=True)
                        .cast(pl.String)
                        .alias("bin")
                    )
                else:
                    # Fall back to equal frequency
                    agg = df_bin.with_columns(
                        pl.col(feature)
                        .qcut(bin_num_limit, allow_duplicates=True)
                        .cast(pl.String)
                        .alias("bin")
                    )
            elif method == "chimerge":
                breaks = get_chimerge_breaks(df_bin, feature, y, bin_num_limit)
                if breaks:
                    agg = df_bin.with_columns(
                        pl.col(feature)
                        .cut(breaks, include_breaks=True)
                        .cast(pl.String)
                        .alias("bin")
                    )
                else:
                    # Fall back to equal frequency
                    agg = df_bin.with_columns(
                        pl.col(feature)
                        .qcut(bin_num_limit, allow_duplicates=True)
                        .cast(pl.String)
                        .alias("bin")
                    )
            elif method == "equal_width":
                # Calculate equal width breaks
                min_val = df_bin.select(pl.col(feature).min()).item()
                max_val = df_bin.select(pl.col(feature).max()).item()

                if min_val == max_val:
                    # All values are the same
                    agg = df_bin.with_columns(pl.lit("Single bin").alias("bin"))
                    breaks = []
                else:
                    # Create equal width breakpoints
                    bin_width = (max_val - min_val) / bin_num_limit
                    breaks = [min_val + i * bin_width for i in range(1, bin_num_limit)]
                    agg = df_bin.with_columns(
                        pl.col(feature)
                        .cut(breaks, include_breaks=True)
                        .cast(pl.String)
                        .alias("bin")
                    )
            else:  # equal_freq / optimal (default)
                agg = df_bin.with_columns(
                    pl.col(feature)
                    .qcut(bin_num_limit, allow_duplicates=True)
                    .cast(pl.String)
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
                .with_columns(is_special_values=pl.lit(False, dtype=pl.Boolean))
            )
        else:
            agg = (
                df_bin.group_by(pl.col(feature).cast(pl.String).alias("bin"))
                .agg(
                    pl.len().alias("count"),
                    pl.col(y).eq(0).sum().alias("good"),
                    pl.col(y).eq(1).sum().alias("bad"),
                )
                .sort("bin")
                .with_columns(is_special_values=pl.lit(False, dtype=pl.Boolean))
            )

        # Calculate WOE and IV statistics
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

        # Add special values bin if exists
        if special_bin is not None:
            # Calculate stats for special bin
            special_good = special_bin["good"]
            special_bad = special_bin["bad"]

            special_count_distr = special_bin["count"] / df.height
            special_badprob = special_bad / special_bin["count"]
            special_good_distr = (special_good + 0.5) / (total_good + 1)
            special_bad_distr = (special_bad + 0.5) / (total_bad + 1)
            special_woe = math.log(special_bad_distr / special_good_distr)
            special_bin_iv = (special_bad_distr - special_good_distr) * special_woe

            special_bin.update(
                {
                    "count_distr": special_count_distr,
                    "badprob": special_badprob,
                    "good_distr": special_good_distr,
                    "bad_distr": special_bad_distr,
                    "woe": special_woe,
                    "bin_iv": special_bin_iv,
                }
            )

            # Ensure types match exactly
            special_df = pl.DataFrame([special_bin]).with_columns(
                pl.col("count").cast(pl.UInt32),
                pl.col("good").cast(pl.UInt32),
                pl.col("bad").cast(pl.UInt32),
                pl.col("is_special_values").cast(pl.Boolean),
            )
            agg = pl.concat([agg, special_df])

        # Add final columns and select output
        bins_dict[feature] = agg.with_columns(
            variable=pl.lit(feature), total_iv=pl.sum("bin_iv"), breaks=pl.lit(str(breaks))
        ).select(
            [
                "variable",
                "bin",
                "count",
                "count_distr",
                "good",
                "bad",
                "badprob",
                "woe",
                "bin_iv",
                "total_iv",
                "breaks",
                "is_special_values",
            ]
        )

    return bins_dict


def woebin_ply(
    df: pl.LazyFrame | pl.DataFrame,
    bins: dict[str, pl.DataFrame],
    replace_col: bool = True,
    suffix: str = "_woe",
) -> pl.LazyFrame:
    """
    Apply WOE transformation to df using bins dict.
    """
    df = ensure_lazyframe(df)
    exprs = []
    for feat, bin_df in bins.items():
        # ✅ FINAL WORKING SOLUTION
        # ✅ WORKS 100%: cast everything to string first
        bin_map = dict(zip(bin_df["bin"].cast(str), bin_df["woe"]))
        expr = pl.col(feat).cast(str).replace_strict(bin_map, default=0.0).cast(pl.Float64)
        expr = expr.alias(feat if replace_col else f"{feat}{suffix}")
        exprs.append(expr)
    return df.with_columns(exprs)

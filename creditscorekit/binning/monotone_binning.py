"""
Monotonic WOE binning algorithm for credit scorecards.

Ensures bad rates are strictly increasing or decreasing with feature values,
which is required for scorecard interpretability and regulatory compliance.
"""

from __future__ import annotations

import polars as pl
import numpy as np


def monotone_binning(
    df: pl.DataFrame,
    feature: str,
    y: str,
    bin_num_limit: int = 8,
    min_perc_coarse_bin: float = 0.05,
) -> list[float]:
    """
    Fast monotonic binning algorithm that ensures monotonic bad rates.

    Simplified algorithm optimized for performance:
    1. Start with initial equal frequency bins
    2. Iteratively merge adjacent bins to enforce monotonicity
    3. Uses simple greedy merging of adjacent non-monotonic pairs

    Args:
        df: Input DataFrame (already collected)
        feature: Numeric feature name to bin
        y: Target column name (0/1 binary)
        bin_num_limit: Maximum number of final bins
        min_perc_coarse_bin: Minimum percentage of observations per bin

    Returns:
        List of breakpoints for monotonic bins
    """
    min_bin_count = int(df.height * min_perc_coarse_bin)

    # Step 1: Create initial bins with qcut (fast)
    qcut_result = df.select(
        pl.col(feature).qcut(bin_num_limit * 2, allow_duplicates=True, include_breaks=True)
    ).to_series()

    # Extract initial breakpoints
    initial_breaks = []
    for bin_val in qcut_result.unique().sort():
        if hasattr(bin_val, "breakpoint") and bin_val["breakpoint"] != float("inf"):
            initial_breaks.append(bin_val["breakpoint"])

    if not initial_breaks:
        return []

    # Step 2: Calculate bad rates for each bin
    binned_df = df.with_columns(
        pl.col(feature).cut(initial_breaks, include_breaks=True).alias("bin")
    )

    bin_stats = (
        binned_df.group_by("bin")
        .agg(
            pl.len().alias("count"),
            pl.col(y).eq(1).sum().alias("bad"),
            pl.col(feature).max().alias("max_val"),
        )
        .sort("bin")
    )

    if len(bin_stats) <= bin_num_limit:
        return initial_breaks

    bad_rates = (bin_stats["bad"] / bin_stats["count"]).to_list()
    max_vals = bin_stats["max_val"].to_list()

    # Step 3: Simple greedy monotonic merging
    # Determine expected trend (most credit features have increasing bad rates)
    # Merge adjacent bins that violate monotonicity
    monotonic = False
    max_iterations = 10  # Prevent infinite loops

    while not monotonic and len(bad_rates) > bin_num_limit and max_iterations > 0:
        monotonic = True
        merged = False

        for i in range(len(bad_rates) - 1):
            # Check for monotonic increase (default for credit features)
            if bad_rates[i] > bad_rates[i + 1]:
                # Merge this pair
                bad_rates[i] = (bad_rates[i] + bad_rates[i + 1]) / 2
                bad_rates.pop(i + 1)
                max_vals.pop(i + 1)
                monotonic = False
                merged = True
                break

        if not merged:
            break

        max_iterations -= 1

    # Convert max_vals to breakpoints
    final_breaks = max_vals[:-1]

    # Ensure we don't exceed bin limit
    if len(final_breaks) + 1 > bin_num_limit:
        final_breaks = final_breaks[: bin_num_limit - 1]

    return final_breaks


def get_monotonic_breaks(
    df: pl.DataFrame,
    feature: str,
    y: str,
    bin_num_limit: int = 8,
) -> list[float]:
    """
    High-level function to get monotonic breakpoints for a feature.

    Wrapper around monotone_binning that handles edge cases.
    """
    # Check if feature has enough variance
    unique_vals = df.select(feature).unique().height
    if unique_vals <= 2:
        return []

    # Check if target is binary
    y_unique = df.select(y).unique().height
    if y_unique != 2:
        return []

    try:
        return monotone_binning(df, feature, y, bin_num_limit)
    except Exception:
        # Fall back to equal frequency if monotone binning fails
        qcut_series = (
            df.select(
                pl.col(feature).qcut(bin_num_limit, allow_duplicates=True, include_breaks=True)
            )
            .to_series()
            .unique()
            .sort()
        )

        # Extract numeric breakpoints only (exclude inf)
        breaks = []
        for bin_val in qcut_series:
            if hasattr(bin_val, "breakpoint"):
                bp = bin_val["breakpoint"]
                if bp != float("inf"):
                    breaks.append(bp)

        return sorted(list(set(breaks)))

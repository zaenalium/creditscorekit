"""
ChiMerge supervised discretization algorithm for credit scoring.

ChiMerge uses chi-squared statistic to merge adjacent bins with similar
class distributions, resulting in statistically meaningful bins.
"""

from __future__ import annotations

import polars as pl
import numpy as np
from scipy.stats import chi2


def chimerge_binning(
    df: pl.DataFrame,
    feature: str,
    y: str,
    bin_num_limit: int = 8,
    min_perc_coarse_bin: float = 0.05,
    confidence_level: float = 0.90,
) -> list[float]:
    """
    Simplified fast ChiMerge supervised discretization algorithm.

    Optimized for performance while maintaining statistical validity.

    Args:
        df: Input DataFrame (already collected)
        feature: Numeric feature name to bin
        y: Target column name (0/1 binary)
        bin_num_limit: Maximum number of final bins
        min_perc_coarse_bin: Minimum percentage of observations per bin
        confidence_level: Confidence level for chi-squared test

    Returns:
        List of breakpoints for ChiMerge bins
    """
    min_bin_count = int(df.height * min_perc_coarse_bin)

    # Step 1: Start with more initial bins than target
    initial_bins = min(bin_num_limit * 2, 20)

    qcut_result = df.select(
        pl.col(feature).qcut(initial_bins, allow_duplicates=True, include_breaks=True)
    ).to_series()

    # Extract initial breakpoints
    initial_breaks = []
    for bin_val in qcut_result.unique().sort():
        if hasattr(bin_val, "breakpoint") and bin_val["breakpoint"] != float("inf"):
            initial_breaks.append(bin_val["breakpoint"])

    if not initial_breaks:
        return []

    # Step 2: Calculate bin statistics
    binned_df = df.with_columns(
        pl.col(feature).cut(initial_breaks, include_breaks=True).alias("bin")
    )

    bin_stats = (
        binned_df.group_by("bin")
        .agg(
            pl.len().alias("count"),
            pl.col(y).eq(0).sum().alias("good"),
            pl.col(y).eq(1).sum().alias("bad"),
            pl.col(feature).max().alias("max_val"),
        )
        .sort("bin")
    )

    if len(bin_stats) <= bin_num_limit:
        return initial_breaks

    good = bin_stats["good"].to_numpy()
    bad = bin_stats["bad"].to_numpy()
    max_vals = bin_stats["max_val"].to_list()

    # Critical chi-squared value (df=1 for 2 classes)
    critical_chi2 = chi2.ppf(confidence_level, df=1)

    # Step 3: Fast merging loop
    max_iterations = 20

    while len(good) > bin_num_limit and max_iterations > 0:
        min_chi2 = float("inf")
        merge_idx = -1

        # Find best pair to merge
        for i in range(len(good) - 1):
            g1, g2 = good[i], good[i + 1]
            b1, b2 = bad[i], bad[i + 1]

            r1 = g1 + b1
            r2 = g2 + b2
            c1 = g1 + g2
            c2 = b1 + b2
            n = r1 + r2

            if n == 0:
                chi_val = 0.0
            else:
                e11 = (r1 * c1) / n
                e12 = (r1 * c2) / n
                e21 = (r2 * c1) / n
                e22 = (r2 * c2) / n

                chi_val = 0.0
                if e11 > 0:
                    chi_val += ((g1 - e11) ** 2) / e11
                if e12 > 0:
                    chi_val += ((b1 - e12) ** 2) / e12
                if e21 > 0:
                    chi_val += ((g2 - e21) ** 2) / e21
                if e22 > 0:
                    chi_val += ((b2 - e22) ** 2) / e22

            if chi_val < min_chi2:
                min_chi2 = chi_val
                merge_idx = i

        # Stop condition
        if min_chi2 >= critical_chi2 and len(good) <= bin_num_limit * 1.2:
            break

        if merge_idx == -1:
            break

        # Merge the pair
        good[merge_idx] = good[merge_idx] + good[merge_idx + 1]
        bad[merge_idx] = bad[merge_idx] + bad[merge_idx + 1]

        good = np.delete(good, merge_idx + 1)
        bad = np.delete(bad, merge_idx + 1)
        max_vals.pop(merge_idx + 1)

        max_iterations -= 1

    # Convert to breakpoints
    final_breaks = max_vals[:-1]

    # Enforce bin limit
    if len(final_breaks) + 1 > bin_num_limit:
        final_breaks = final_breaks[: bin_num_limit - 1]

    return final_breaks


def get_chimerge_breaks(
    df: pl.DataFrame,
    feature: str,
    y: str,
    bin_num_limit: int = 8,
) -> list[float]:
    """
    High-level function to get ChiMerge breakpoints for a feature.

    Wrapper around chimerge_binning that handles edge cases.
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
        return chimerge_binning(df, feature, y, bin_num_limit)
    except Exception:
        # Fall back to equal frequency if ChiMerge fails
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

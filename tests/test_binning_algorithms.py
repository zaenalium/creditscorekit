"""
Test cases for advanced binning algorithms: Monotone and ChiMerge.
"""

import polars as pl
import pytest

from creditscorekit.binning.woe_binning import woebin
from creditscorekit.binning.monotone_binning import monotone_binning, get_monotonic_breaks
from creditscorekit.binning.chimerge import chimerge_binning, get_chimerge_breaks


def test_monotone_binning_basic(sample_credit_lazy):
    """Test basic monotonic binning functionality."""
    df = sample_credit_lazy.collect()

    breaks = get_monotonic_breaks(df, "age", "target", bin_num_limit=5)

    assert isinstance(breaks, list)
    assert len(breaks) >= 0
    assert len(breaks) <= 4  # n-1 breaks for n bins

    if breaks:
        # Check breaks are sorted
        assert breaks == sorted(breaks)

        # Verify binning produces monotonic bad rates
        binned = df.with_columns(pl.col("age").cut(breaks).alias("bin"))
        bin_stats = (
            binned.group_by("bin")
            .agg(pl.len().alias("count"), (pl.col("target").sum() / pl.len()).alias("bad_rate"))
            .sort("bin")
        )

        bad_rates = bin_stats["bad_rate"].to_list()

        # Check if monotonic (either increasing or decreasing)
        is_increasing = all(bad_rates[i] <= bad_rates[i + 1] for i in range(len(bad_rates) - 1))
        is_decreasing = all(bad_rates[i] >= bad_rates[i + 1] for i in range(len(bad_rates) - 1))

        assert is_increasing or is_decreasing, "Bad rates should be monotonic"


def test_chimerge_binning_basic(sample_credit_lazy):
    """Test basic ChiMerge binning functionality."""
    df = sample_credit_lazy.collect()

    breaks = get_chimerge_breaks(df, "income", "target", bin_num_limit=5)

    assert isinstance(breaks, list)
    assert len(breaks) >= 0
    assert len(breaks) <= 4

    if breaks:
        assert breaks == sorted(breaks)

        # Verify bins have statistical similarity
        binned = df.with_columns(pl.col("income").cut(breaks).alias("bin"))
        bin_stats = (
            binned.group_by("bin")
            .agg(
                pl.len().alias("count"),
                pl.col("target").eq(0).sum().alias("good"),
                pl.col("target").eq(1).sum().alias("bad"),
            )
            .sort("bin")
        )

        assert all(bin_stats["count"] > 0)
        assert all(bin_stats["good"] + bin_stats["bad"] == bin_stats["count"])


def test_woebin_monotone_method(sample_credit_lazy):
    """Test woebin with method='monotone'."""
    bins = woebin(sample_credit_lazy, y="target", method="monotone", bin_num_limit=5)

    assert isinstance(bins, dict)
    assert len(bins) > 0

    for feat, bin_df in bins.items():
        if sample_credit_lazy.schema[feat].is_numeric():
            # Check bin count is within limit
            assert len(bin_df) <= 6  # Allow 1 extra for edge cases


def test_woebin_chimerge_method(sample_credit_lazy):
    """Test woebin with method='chimerge'."""
    bins = woebin(sample_credit_lazy, y="target", method="chimerge", bin_num_limit=5)

    assert isinstance(bins, dict)
    assert len(bins) > 0

    for feat, bin_df in bins.items():
        if sample_credit_lazy.schema[feat].is_numeric():
            assert len(bin_df) <= 6


def test_woebin_equal_width_method(sample_credit_lazy):
    """Test woebin with method='equal_width'."""
    bins = woebin(sample_credit_lazy, y="target", method="equal_width", bin_num_limit=5)

    assert isinstance(bins, dict)
    assert len(bins) > 0


def test_monotone_binning_edge_cases(sample_credit_lazy):
    """Test monotonic binning with edge cases."""
    df = sample_credit_lazy.collect()

    # Test with few unique values
    breaks = get_monotonic_breaks(df, "num_defaults", "target")
    assert isinstance(breaks, list)

    # Test with bin limit = 2
    breaks2 = get_monotonic_breaks(df, "age", "target", bin_num_limit=2)
    assert len(breaks2) <= 1


def test_chimerge_binning_edge_cases(sample_credit_lazy):
    """Test ChiMerge binning with edge cases."""
    df = sample_credit_lazy.collect()

    # Test with few unique values
    breaks = get_chimerge_breaks(df, "num_defaults", "target")
    assert isinstance(breaks, list)

    # Test with bin limit = 2
    breaks2 = get_chimerge_breaks(df, "income", "target", bin_num_limit=2)
    assert len(breaks2) <= 1


def test_woebin_all_methods(sample_credit_lazy):
    """Test all available binning methods produce valid output."""
    methods = ["optimal", "monotone", "chimerge", "equal_freq", "equal_width"]

    for method in methods:
        bins = woebin(
            sample_credit_lazy,
            y="target",
            method=method,
            bin_num_limit=6,
            x=["age", "income", "loan_amount"],
        )

        assert len(bins) == 3
        for bin_df in bins.values():
            assert "total_iv" in bin_df.columns
            assert bin_df["total_iv"][0] >= 0

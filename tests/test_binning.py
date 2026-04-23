"""
Test cases for WOE binning functionality.
"""

import polars as pl
import pytest

from creditscorekit.binning.woe_binning import woebin, woebin_ply
from creditscorekit.binning.bin_adjuster import woebin_adj


def test_woebin_basic(sample_credit_lazy):
    """Test basic WOE binning functionality."""
    bins = woebin(sample_credit_lazy, y="target", bin_num_limit=5)

    # Check output structure
    assert isinstance(bins, dict)
    assert len(bins) > 0

    # Check each feature bin dataframe
    for feat, bin_df in bins.items():
        assert isinstance(bin_df, pl.DataFrame)
        required_cols = [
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
        ]
        assert all(col in bin_df.columns for col in required_cols)
        assert bin_df["variable"][0] == feat
        assert bin_df["total_iv"].is_not_nan().all()


def test_woebin_specific_features(sample_credit_lazy):
    """Test WOE binning with specific feature list."""
    features = ["age", "income", "loan_amount"]
    bins = woebin(sample_credit_lazy, y="target", x=features, bin_num_limit=5)

    assert set(bins.keys()) == set(features)


def test_woebin_ply(sample_credit_lazy, sample_bins):
    """Test WOE transformation application."""
    transformed = woebin_ply(sample_credit_lazy, sample_bins, replace_col=False)
    transformed_df = transformed.collect()

    # Check _woe columns are created
    for feat in sample_bins.keys():
        assert f"{feat}_woe" in transformed_df.columns
        assert transformed_df[f"{feat}_woe"].dtype == pl.Float64


def test_woebin_ply_replace(sample_credit_lazy, sample_bins):
    """Test WOE transformation with column replacement."""
    original_df = sample_credit_lazy.collect()
    transformed = woebin_ply(sample_credit_lazy, sample_bins, replace_col=True)
    transformed_df = transformed.collect()

    # Check original columns are replaced
    for feat in sample_bins.keys():
        assert feat in transformed_df.columns
        assert transformed_df[feat].dtype == pl.Float64
        # Verify values changed from original
        assert not transformed_df[feat].equals(original_df[feat])


def test_woebin_adj(sample_credit_lazy, sample_bins):
    """Test manual bin adjustment."""
    # Adjust age bins to custom breakpoints
    breaks_list = {"age": [25, 35, 45, 55, 65]}
    adjusted_bins = woebin_adj(sample_credit_lazy, "target", sample_bins, breaks_list)

    # Check age bins were updated
    assert "age" in adjusted_bins
    age_bins = adjusted_bins["age"]
    assert len(age_bins) == 6  # 5 breakpoints = 6 bins

    # Check other features remain unchanged
    for feat in sample_bins.keys():
        if feat != "age":
            assert adjusted_bins[feat].equals(sample_bins[feat])


@pytest.mark.skip(reason="Special values handling requires full implementation")
def test_woebin_special_values(sample_credit_lazy):
    """Test binning with special values handling."""
    # Add some special values to test data
    df = sample_credit_lazy.with_columns(
        pl.when(pl.col("age") < 20).then(-999).otherwise(pl.col("age")).alias("age")
    )

    bins = woebin(df, y="target", special_values=[-999], bin_num_limit=5)
    age_bins = bins["age"]

    # Check special value bin exists
    assert any("[-inf, 20)" in str(bin_val) or bin_val == -999 for bin_val in age_bins["bin"])

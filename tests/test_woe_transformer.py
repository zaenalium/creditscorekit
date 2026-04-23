"""
Test cases for WOE Transformer sklearn compatibility.
"""

import polars as pl
import pytest
from sklearn.pipeline import Pipeline

from creditscorekit.binning.woe_transformer import WOETransformer
from creditscorekit.preprocessing.missing import MissingImputer


def test_woe_transformer_fit(sample_credit_lazy):
    """Test WOETransformer fit method."""
    df = sample_credit_lazy.collect()
    X = df.drop("target")
    y = df["target"]

    transformer = WOETransformer(bin_num_limit=5)
    transformer.fit(X, y)

    assert hasattr(transformer, "bins_")
    assert hasattr(transformer, "feature_names_in_")
    assert hasattr(transformer, "iv_")
    assert len(transformer.bins_) == len(X.columns)
    assert len(transformer.iv_) == len(X.columns)


def test_woe_transformer_transform(sample_credit_lazy):
    """Test WOETransformer transform method."""
    df = sample_credit_lazy.collect()
    X = df.drop("target")
    y = df["target"]

    transformer = WOETransformer(bin_num_limit=5, replace_col=False)
    transformer.fit(X, y)

    transformed = transformer.transform(X)
    assert isinstance(transformed, pl.DataFrame)

    # Check output columns
    expected_cols = [f"{col}_woe" for col in X.columns]
    assert all(col in transformed.columns for col in expected_cols)


def test_woe_transformer_fit_transform(sample_credit_lazy):
    """Test WOETransformer fit_transform method."""
    df = sample_credit_lazy.collect()
    X = df.drop("target")
    y = df["target"]

    transformer = WOETransformer(bin_num_limit=5)
    transformed = transformer.fit_transform(X, y)

    assert isinstance(transformed, pl.DataFrame)
    assert len(transformed.columns) == len(X.columns)


def test_woe_transformer_get_feature_names_out(sample_credit_lazy):
    """Test get_feature_names_out implementation."""
    df = sample_credit_lazy.collect()
    X = df.drop("target")
    y = df["target"]

    # Test with replace=False
    transformer = WOETransformer(replace_col=False, suffix="_woe")
    transformer.fit(X, y)

    feature_names = transformer.get_feature_names_out()
    expected = [f"{col}_woe" for col in X.columns]
    assert feature_names == expected

    # Test with replace=True
    transformer2 = WOETransformer(replace_col=True)
    transformer2.fit(X, y)

    feature_names2 = transformer2.get_feature_names_out()
    assert feature_names2 == list(X.columns)


def test_woe_transformer_in_pipeline(sample_credit_lazy):
    """Test WOETransformer works in sklearn Pipeline."""
    df = sample_credit_lazy.collect()
    X = df.drop("target")
    y = df["target"]

    # Create pipeline with preprocessing + WOE
    pipeline = Pipeline(
        [("imputer", MissingImputer(strategy="median")), ("woe", WOETransformer(bin_num_limit=5))]
    )

    transformed = pipeline.fit_transform(X, y)

    assert isinstance(transformed, pl.DataFrame)
    assert len(transformed) == len(X)


def test_woe_transformer_lazyframe_input(sample_credit_lazy):
    """Test WOETransformer accepts LazyFrame as input."""
    X = sample_credit_lazy.drop("target")
    y = sample_credit_lazy.select("target").collect().to_series()

    transformer = WOETransformer(bin_num_limit=5)
    transformer.fit(X, y)

    # Transform with LazyFrame
    transformed = transformer.transform(X)
    assert isinstance(transformed, pl.DataFrame)

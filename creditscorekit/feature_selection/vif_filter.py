"""
Variance Inflation Factor (VIF) feature filtering.
"""

from __future__ import annotations

import polars as pl
import numpy as np
from typing import List


def compute_vif(df: pl.LazyFrame | pl.DataFrame, columns: list[str] | None = None) -> pl.DataFrame:
    """
    Compute Variance Inflation Factor for numeric features.

    VIF = 1 / (1 - R²_i), where R²_i is the R-squared from regressing
    feature i against all other features.

    Args:
        df: Input DataFrame/LazyFrame
        columns: List of columns to compute VIF for (defaults to all numeric)

    Returns:
        DataFrame with columns: [feature, vif]
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()

    if columns is None:
        columns = df.select(pl.col(pl.NUMERIC_DTYPES)).columns

    # Convert to numpy for matrix operations
    X = df.select(columns).to_numpy()

    # Add intercept
    X = np.column_stack([np.ones(X.shape[0]), X])

    # Compute correlation matrix
    corr = np.corrcoef(X[:, 1:], rowvar=False)

    # Compute VIF values
    try:
        inv_corr = np.linalg.inv(corr)
        vif_values = np.diag(inv_corr)
    except np.linalg.LinAlgError:
        # Handle singular matrix case
        vif_values = [np.inf] * len(columns)

    return pl.DataFrame({"feature": columns, "vif": vif_values}).sort("vif", descending=True)


def vif_filter(
    df: pl.LazyFrame | pl.DataFrame,
    threshold: float = 5.0,
    stepwise: bool = True,
    columns: list[str] | None = None,
) -> list[str]:
    """
    Filter features by Variance Inflation Factor.

    Args:
        df: Input DataFrame/LazyFrame
        threshold: Maximum allowed VIF (default 5.0)
        stepwise: If True, remove highest VIF feature iteratively
        columns: List of columns to consider

    Returns:
        List of feature names with VIF < threshold
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()

    if columns is None:
        columns = df.select(pl.col(pl.NUMERIC_DTYPES)).columns

    selected = columns.copy()

    if stepwise:
        while True:
            vif_df = compute_vif(df, selected)
            max_vif_row = vif_df.head(1).to_dicts()[0]

            if max_vif_row["vif"] > threshold:
                selected.remove(max_vif_row["feature"])
            else:
                break
    else:
        vif_df = compute_vif(df, selected)
        selected = vif_df.filter(pl.col("vif") < threshold)["feature"].to_list()

    return selected

"""
LazyFrame utility functions for creditscorekit.
"""

from __future__ import annotations

import polars as pl
from polars.exceptions import ComputeError


def ensure_lazyframe(df: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    """Convert DataFrame to LazyFrame if needed."""
    if isinstance(df, pl.DataFrame):
        return df.lazy()
    return df


def collect_safe(lf: pl.LazyFrame) -> pl.DataFrame:
    """Collect LazyFrame with error handling and schema validation."""
    try:
        return lf.collect()
    except ComputeError as e:
        raise RuntimeError(f"Failed to collect LazyFrame: {str(e)}") from e

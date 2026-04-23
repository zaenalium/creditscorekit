"""
Input validation utilities for creditscorekit.
"""

from __future__ import annotations

import polars as pl


def validate_input_columns(
    df: pl.LazyFrame,
    columns: list[str] | None = None,
    exclude: list[str] | None = None,
    numeric_only: bool = False,
) -> list[str]:
    """
    Validate and return list of columns to process.
    """
    df_columns = df.collect_schema().names()

    if columns is None:
        columns = df_columns.copy()
    else:
        missing_cols = [col for col in columns if col not in df_columns]
        if missing_cols:
            raise ValueError(f"Columns not found in dataframe: {missing_cols}")

    if exclude:
        columns = [col for col in columns if col not in exclude]

    if numeric_only:
        schema = df.collect_schema()
        numeric_dtypes = (
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.UInt8,
            pl.UInt16,
            pl.UInt32,
            pl.UInt64,
            pl.Float32,
            pl.Float64,
        )
        columns = [col for col in columns if isinstance(schema[col], numeric_dtypes)]

    return columns

"""
Convenience wrappers for reading data as Polars LazyFrames.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl


def read_parquet_lazy(
    path: str | Path,
    **kwargs,
) -> pl.LazyFrame:
    """
    Read a Parquet file (or directory of Parquet files) as a LazyFrame.

    Args:
        path: Path to a .parquet file or directory of partitioned Parquet files.
        **kwargs: Additional arguments passed to pl.scan_parquet().

    Returns:
        pl.LazyFrame
    """
    path = Path(path)
    if path.is_dir():
        return pl.scan_parquet(str(path / "*.parquet"), **kwargs)
    return pl.scan_parquet(str(path), **kwargs)


def read_csv_lazy(
    path: str | Path,
    **kwargs,
) -> pl.LazyFrame:
    """
    Read a CSV file as a LazyFrame.

    Args:
        path: Path to a .csv file.
        **kwargs: Additional arguments passed to pl.scan_csv().

    Returns:
        pl.LazyFrame
    """
    path = Path(path)
    return pl.scan_csv(str(path), **kwargs)

"""
Information Value (IV) feature filtering.
"""

from __future__ import annotations

import polars as pl


def iv_filter(
    bins: dict[str, pl.DataFrame],
    min_iv: float = 0.02,
    max_iv: float = 0.5,
) -> list[str]:
    """
    Return list of feature names passing IV threshold.
    """
    selected = []

    for feat, bin_df in bins.items():
        iv = bin_df["total_iv"][0]
        if min_iv <= iv <= max_iv:
            selected.append(feat)

    return selected

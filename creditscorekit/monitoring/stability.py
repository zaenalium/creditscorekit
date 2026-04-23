"""
Score stability monitoring over time windows.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.metrics import auc, roc_curve


def score_stability(
    df: pl.LazyFrame | pl.DataFrame,
    score_col: str,
    label_col: str,
    time_col: str,
    window: str = "1mo",
    min_samples: int = 100,
) -> pl.DataFrame:
    """
    Compute Gini and KS over rolling time windows for score monitoring.

    Args:
        df: Dataset with scores, labels, and timestamps.
        score_col: Column name for predicted scores.
        label_col: Column name for binary target (0/1).
        time_col: Column name for timestamp/date.
        window: Polars rolling window expression (e.g. "1mo", "1w", "30d").
        min_samples: Minimum samples per window to compute metrics.

    Returns:
        pl.DataFrame with columns:
            [window_start, window_end, n_samples, bad_rate, ks, auc, gini]
    """
    if isinstance(df, pl.LazyFrame):
        df = df.collect()

    df = df.sort(time_col)

    window_expr = pl.col(time_col).dt.truncate(window).alias("_window")

    result = (
        df.with_columns(window_expr)
        .group_by("_window")
        .agg(
            pl.col(time_col).min().alias("window_start"),
            pl.col(time_col).max().alias("window_end"),
            pl.len().alias("n_samples"),
            pl.col(label_col).mean().alias("bad_rate"),
            pl.col(score_col).alias("_scores"),
            pl.col(label_col).alias("_labels"),
        )
        .sort("window_start")
    )

    rows = []
    for row in result.iter_rows(named=True):
        n = row["n_samples"]
        if n < min_samples:
            rows.append(
                {
                    "window_start": row["window_start"],
                    "window_end": row["window_end"],
                    "n_samples": n,
                    "bad_rate": row["bad_rate"],
                    "ks": None,
                    "auc": None,
                    "gini": None,
                }
            )
            continue

        scores = np.array(row["_scores"])
        labels = np.array(row["_labels"])

        if len(set(labels)) < 2:
            rows.append(
                {
                    "window_start": row["window_start"],
                    "window_end": row["window_end"],
                    "n_samples": n,
                    "bad_rate": row["bad_rate"],
                    "ks": None,
                    "auc": None,
                    "gini": None,
                }
            )
            continue

        fpr, tpr, _ = roc_curve(labels, scores)
        auc_val = auc(fpr, tpr)
        ks_val = float(np.max(tpr - fpr))
        gini_val = 2 * auc_val - 1

        rows.append(
            {
                "window_start": row["window_start"],
                "window_end": row["window_end"],
                "n_samples": n,
                "bad_rate": round(row["bad_rate"], 6),
                "ks": round(ks_val, 6),
                "auc": round(auc_val, 6),
                "gini": round(gini_val, 6),
            }
        )

    return pl.DataFrame(rows)

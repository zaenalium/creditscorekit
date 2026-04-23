"""
Population Stability Index for score/feature monitoring.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from creditscorekit.utils.lazy_utils import ensure_lazyframe


def perf_psi(
    base: pl.LazyFrame | pl.DataFrame,
    compare: pl.LazyFrame | pl.DataFrame,
    score_col: str,
    n_bins: int = 10,
    bucket_method: str = "fixed",
) -> dict:
    """
    Compute PSI for a score column between base and compare datasets.

    Args:
        base: Reference/base dataset (e.g. training period).
        compare: Current/comparison dataset (e.g. production period).
        score_col: Name of the score column to monitor.
        n_bins: Number of bins for PSI calculation.
        bucket_method: Binning method - "fixed" for equal-width, "quantile" for equal-freq.

    Returns:
        dict with keys:
            - psi: float — overall PSI value
            - psi_df: pl.DataFrame — per-bin detail with columns
                [bin_idx, bin_min, bin_max, base_count, base_pct,
                 compare_count, compare_pct, psi_bin]
            - status: str — "stable" (<0.1), "moderate" (0.1-0.2), "significant" (>0.2)
    """
    base = ensure_lazyframe(base)
    compare = ensure_lazyframe(compare)

    base_len = base.select(pl.len()).collect().item()
    compare_len = compare.select(pl.len()).collect().item()

    if bucket_method == "quantile":
        bin_edges = (
            base.select(pl.col(score_col).quantile(i / n_bins) for i in range(n_bins + 1))
            .collect()
            .row(0)
        )
        bin_edges = sorted(set(bin_edges))
    else:
        base_min = base.select(pl.col(score_col).min()).collect().item()
        base_max = base.select(pl.col(score_col).max()).collect().item()
        step = (base_max - base_min) / n_bins
        bin_edges = [base_min + step * i for i in range(n_bins + 1)]
        bin_edges[-1] = base_max + 1e-10

    def _bin_counts(lf: pl.LazyFrame, col: str, edges: list[float]) -> pl.DataFrame:
        expr = pl.lit(0)
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            if i == len(edges) - 2:
                expr = (
                    pl.when((pl.col(col) >= lo) & (pl.col(col) <= hi))
                    .then(pl.lit(i))
                    .otherwise(expr)
                )
            else:
                expr = (
                    pl.when((pl.col(col) >= lo) & (pl.col(col) < hi))
                    .then(pl.lit(i))
                    .otherwise(expr)
                )
        return (
            lf.with_columns(expr.alias("_bin_idx"))
            .group_by("_bin_idx")
            .agg(pl.len().alias("count"))
            .collect()
        )

    base_counts = _bin_counts(base, score_col, bin_edges)
    compare_counts = _bin_counts(compare, score_col, bin_edges)

    all_bins = pl.DataFrame({"_bin_idx": list(range(len(bin_edges) - 1))})
    base_counts = all_bins.join(base_counts, on="_bin_idx", how="left").fill_null(0)
    compare_counts = all_bins.join(compare_counts, on="_bin_idx", how="left").fill_null(0)

    psi_rows = []
    total_psi = 0.0

    for i in range(len(bin_edges) - 1):
        b_count = base_counts.filter(pl.col("_bin_idx") == i)["count"][0]
        c_count = compare_counts.filter(pl.col("_bin_idx") == i)["count"][0]

        b_pct = b_count / base_len if base_len > 0 else 0.0
        c_pct = c_count / compare_len if compare_len > 0 else 0.0

        psi_bin = 0.0 if b_pct == 0 or c_pct == 0 else (c_pct - b_pct) * np.log(c_pct / b_pct)

        total_psi += psi_bin
        psi_rows.append(
            {
                "bin_idx": i,
                "bin_min": bin_edges[i],
                "bin_max": bin_edges[i + 1],
                "base_count": b_count,
                "base_pct": round(b_pct, 6),
                "compare_count": c_count,
                "compare_pct": round(c_pct, 6),
                "psi_bin": round(psi_bin, 6),
            }
        )

    psi_df = pl.DataFrame(psi_rows)
    status = "stable" if total_psi < 0.1 else "moderate" if total_psi < 0.2 else "significant"

    return {"psi": round(total_psi, 6), "psi_df": psi_df, "status": status}

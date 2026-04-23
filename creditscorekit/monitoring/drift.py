"""
Feature drift detection.
"""

from __future__ import annotations

from typing import Literal
import polars as pl

from creditscorekit.utils.lazy_utils import ensure_lazyframe
from creditscorekit.feature_selection.psi_filter import compute_psi


def feature_drift(
    base_df: pl.LazyFrame,
    current_df: pl.LazyFrame,
    features: list[str],
    method: Literal["psi", "ks", "wasserstein"] = "psi",
    bins: dict[str, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """
    Detect feature-level distribution drift between base and current period.
    """
    base_df = ensure_lazyframe(base_df)
    current_df = ensure_lazyframe(current_df)

    if method == "psi":
        return compute_psi(base_df, current_df, features, bins)

    drift_results = []

    for feat in features:
        base_vals = base_df.select(feat).collect().to_numpy().ravel()
        curr_vals = current_df.select(feat).collect().to_numpy().ravel()

        if method == "ks":
            from scipy.stats import ks_2samp

            stat, pval = ks_2samp(base_vals, curr_vals)
            status = "stable" if pval > 0.05 else "warning" if pval > 0.01 else "drift"
        elif method == "wasserstein":
            from scipy.stats import wasserstein_distance

            stat = wasserstein_distance(base_vals, curr_vals)
            status = "stable"
            pval = None
        else:
            raise ValueError(f"Unknown drift method: {method}")

        drift_results.append(
            {"feature": feat, "statistic": stat, "p_value": pval, "status": status}
        )

    return pl.DataFrame(drift_results)

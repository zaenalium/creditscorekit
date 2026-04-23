"""
Population Stability Index (PSI) feature filtering.
"""

from __future__ import annotations

import polars as pl

from creditscorekit.utils.lazy_utils import ensure_lazyframe
from creditscorekit.utils.validation import validate_input_columns


def compute_psi(
    base: pl.LazyFrame,
    compare: pl.LazyFrame,
    columns: list[str],
    bins: dict[str, pl.DataFrame] | None = None,
    buckets: int = 10,
) -> pl.DataFrame:
    """
    Compute PSI for each feature between base and compare datasets.
    """
    base = ensure_lazyframe(base)
    compare = ensure_lazyframe(compare)
    columns = validate_input_columns(base, columns, numeric_only=True)

    psi_results = []

    for col in columns:
        base_agg = (
            base.select(pl.col(col).qcut(buckets, include_breaks=True).alias("bin"))
            .group_by("bin")
            .agg(pl.len().alias("count_base"))
        )

        comp_agg = (
            compare.select(pl.col(col).qcut(buckets, include_breaks=True).alias("bin"))
            .group_by("bin")
            .agg(pl.len().alias("count_comp"))
        )

        joined = base_agg.join(comp_agg, on="bin", how="outer").fill_null(0)

        total_base = joined.select(pl.sum("count_base")).collect().item()
        total_comp = joined.select(pl.sum("count_comp")).collect().item()

        psi = (
            joined.with_columns(
                (pl.col("count_base") / total_base).alias("perc_base"),
                (pl.col("count_comp") / total_comp).alias("perc_comp"),
            )
            .with_columns(
                pl.when(pl.col("perc_base") == 0)
                .then(0.0)
                .when(pl.col("perc_comp") == 0)
                .then(0.0)
                .otherwise(
                    (pl.col("perc_comp") - pl.col("perc_base"))
                    * (pl.col("perc_comp") / pl.col("perc_base")).log()
                )
                .alias("psi_bin")
            )
            .select(pl.sum("psi_bin"))
            .collect()
            .item()
        )

        status = "stable" if psi < 0.1 else "moderate" if psi < 0.2 else "significant"
        psi_results.append({"feature": col, "psi": psi, "status": status})

    return pl.DataFrame(psi_results)


def psi_filter(
    psi_df: pl.DataFrame,
    threshold: float = 0.2,
) -> list[str]:
    """Return feature names where PSI < threshold (stable features)."""
    return psi_df.filter(pl.col("psi") < threshold)["feature"].to_list()

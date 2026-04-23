"""
Missing value imputation using Polars lazy operations.
"""

from __future__ import annotations

from typing import Literal
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin

from creditscorekit.utils.lazy_utils import ensure_lazyframe
from creditscorekit.utils.validation import validate_input_columns


def impute_missing(
    df: pl.LazyFrame,
    strategy: Literal["median", "mean", "mode", "constant", "woe_group"] = "median",
    fill_value: float | str | None = None,
    columns: list[str] | None = None,
    y: str | None = None,
) -> pl.LazyFrame:
    """
    Impute missing values using Polars lazy expressions.
    """
    df = ensure_lazyframe(df)
    columns = validate_input_columns(df, columns, numeric_only=True)

    exprs = []
    for col in columns:
        if strategy == "median":
            expr = pl.col(col).fill_null(pl.median(col))
        elif strategy == "mean":
            expr = pl.col(col).fill_null(pl.mean(col))
        elif strategy == "mode":
            expr = pl.col(col).fill_null(pl.col(col).mode().first())
        elif strategy == "constant":
            if fill_value is None:
                raise ValueError("fill_value must be provided for constant strategy")
            expr = pl.col(col).fill_null(fill_value)
        elif strategy == "woe_group":
            if y is None:
                raise ValueError("y (target column name) must be provided for woe_group strategy")

            # Calculate WOE for missing group
            total_good = pl.col(y).eq(0).sum()
            total_bad = pl.col(y).eq(1).sum()

            missing_good = pl.col(y).filter(pl.col(col).is_null()).eq(0).sum()
            missing_bad = pl.col(y).filter(pl.col(col).is_null()).eq(1).sum()

            # Laplace smoothing
            good_distr = (missing_good + 0.5) / (total_good + 1)
            bad_distr = (missing_bad + 0.5) / (total_bad + 1)

            woe_missing = (bad_distr / good_distr).log()

            expr = pl.col(col).fill_null(woe_missing)
        else:
            raise ValueError(f"Unknown imputation strategy: {strategy}")

        exprs.append(expr.alias(col))

    return df.with_columns(exprs)


class MissingImputer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer wrapping impute_missing().
    """

    def __init__(
        self,
        strategy: Literal["median", "mean", "mode", "constant", "woe_group"] = "median",
        fill_value: float | str | None = None,
        columns: list[str] | None = None,
    ):
        self.strategy = strategy
        self.fill_value = fill_value
        self.columns = columns
        self.fill_stats_: dict[str, float | str] = {}
        self.feature_names_in_: list[str] = []

    def fit(self, X: pl.DataFrame | pl.LazyFrame, y=None) -> "MissingImputer":
        X = ensure_lazyframe(X)
        self.feature_names_in_ = validate_input_columns(X, self.columns, numeric_only=True)

        if self.strategy == "woe_group":
            if y is None:
                raise ValueError("y must be provided for woe_group strategy")

            if not isinstance(y, pl.Series):
                y = pl.Series(name="_target_", values=y)

            X = X.with_columns(y.alias("_target_"))

        agg_exprs = []
        for col in self.feature_names_in_:
            if self.strategy == "median":
                agg_exprs.append(pl.median(col).alias(col))
            elif self.strategy == "mean":
                agg_exprs.append(pl.mean(col).alias(col))
            elif self.strategy == "mode":
                agg_exprs.append(pl.col(col).mode().first().alias(col))
            elif self.strategy == "constant":
                self.fill_stats_[col] = self.fill_value
                continue
            elif self.strategy == "woe_group":
                # Calculate WOE for missing group during fit
                total_good = pl.col("_target_").eq(0).sum()
                total_bad = pl.col("_target_").eq(1).sum()

                missing_good = pl.col("_target_").filter(pl.col(col).is_null()).eq(0).sum()
                missing_bad = pl.col("_target_").filter(pl.col(col).is_null()).eq(1).sum()

                woe_missing = ((missing_bad + 0.5) / (total_bad + 1)) / (
                    (missing_good + 0.5) / (total_good + 1)
                )
                agg_exprs.append(woe_missing.log().alias(col))
            else:
                raise ValueError(f"Unknown strategy: {self.strategy}")

        if agg_exprs:
            stats = X.select(agg_exprs).collect().to_dicts()[0]
            self.fill_stats_.update(stats)

        return self

    def transform(self, X: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
        X = ensure_lazyframe(X)

        exprs = [
            pl.col(col).fill_null(self.fill_stats_[col]).alias(col)
            for col in self.feature_names_in_
        ]

        result = X.with_columns(exprs)
        return result.collect()

    def get_feature_names_out(self, input_features=None) -> list[str]:
        return self.feature_names_in_.copy()

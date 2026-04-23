"""
Outlier capping using Polars lazy operations.
"""

from __future__ import annotations

from typing import Literal
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin

from creditscorekit.utils.lazy_utils import ensure_lazyframe
from creditscorekit.utils.validation import validate_input_columns


def cap_outliers(
    df: pl.LazyFrame,
    method: Literal["iqr", "percentile", "std"] = "percentile",
    lower: float = 0.01,
    upper: float = 0.99,
    columns: list[str] | None = None,
    iqr_factor: float = 1.5,
) -> pl.LazyFrame:
    """
    Cap outliers using Polars lazy quantile expressions.
    """
    df = ensure_lazyframe(df)
    columns = validate_input_columns(df, columns, numeric_only=True)

    exprs = []
    for col in columns:
        if method == "percentile":
            lower_bound = pl.col(col).quantile(lower)
            upper_bound = pl.col(col).quantile(upper)
        elif method == "iqr":
            q25 = pl.col(col).quantile(0.25)
            q75 = pl.col(col).quantile(0.75)
            iqr = q75 - q25
            lower_bound = q25 - iqr_factor * iqr
            upper_bound = q75 + iqr_factor * iqr
        elif method == "std":
            mean = pl.mean(col)
            std = pl.std(col)
            lower_bound = mean - lower * std
            upper_bound = mean + upper * std
        else:
            raise ValueError(f"Unknown outlier method: {method}")

        expr = pl.col(col).clip(lower_bound, upper_bound).alias(col)
        exprs.append(expr)

    return df.with_columns(exprs)


class OutlierCapper(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer wrapping cap_outliers().
    """

    def __init__(
        self,
        method: Literal["iqr", "percentile", "std"] = "percentile",
        lower: float = 0.01,
        upper: float = 0.99,
        columns: list[str] | None = None,
        iqr_factor: float = 1.5,
    ):
        self.method = method
        self.lower = lower
        self.upper = upper
        self.columns = columns
        self.bounds_: dict[str, tuple[float, float]] = {}
        self.feature_names_in_: list[str] = []

    def fit(self, X: pl.DataFrame | pl.LazyFrame, y=None) -> "OutlierCapper":
        X = ensure_lazyframe(X)
        self.feature_names_in_ = validate_input_columns(X, self.columns, numeric_only=True)

        agg_exprs = []
        for col in self.feature_names_in_:
            if self.method == "percentile":
                agg_exprs.extend(
                    [
                        pl.col(col).quantile(self.lower).alias(f"{col}_lower"),
                        pl.col(col).quantile(self.upper).alias(f"{col}_upper"),
                    ]
                )
            elif self.method == "iqr":
                agg_exprs.extend(
                    [
                        pl.col(col).quantile(0.25).alias(f"{col}_q25"),
                        pl.col(col).quantile(0.75).alias(f"{col}_q75"),
                    ]
                )
            elif self.method == "std":
                agg_exprs.extend(
                    [
                        pl.mean(col).alias(f"{col}_mean"),
                        pl.std(col).alias(f"{col}_std"),
                    ]
                )

        stats = X.select(agg_exprs).collect().to_dicts()[0]

        for col in self.feature_names_in_:
            if self.method == "percentile":
                l = stats[f"{col}_lower"]
                u = stats[f"{col}_upper"]
            elif self.method == "iqr":
                q25 = stats[f"{col}_q25"]
                q75 = stats[f"{col}_q75"]
                iqr = q75 - q25
                l = q25 - 1.5 * iqr
                u = q75 + 1.5 * iqr
            elif self.method == "std":
                mean = stats[f"{col}_mean"]
                std = stats[f"{col}_std"]
                l = mean - self.lower * std
                u = mean + self.upper * std

            self.bounds_[col] = (l, u)

        return self

    def transform(self, X: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
        X = ensure_lazyframe(X)

        exprs = [pl.col(col).clip(*self.bounds_[col]).alias(col) for col in self.feature_names_in_]

        result = X.with_columns(exprs)
        return result.collect()

    def get_feature_names_out(self, input_features=None) -> list[str]:
        return self.feature_names_in_.copy()

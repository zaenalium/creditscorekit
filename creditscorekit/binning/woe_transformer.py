"""
Sklearn-compatible WOE Transformer.
"""

from __future__ import annotations

from typing import Literal
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin

from creditscorekit.utils.lazy_utils import ensure_lazyframe
from creditscorekit.binning.woe_binning import woebin, woebin_ply


class WOETransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible WOE encoder for use in Pipeline.
    """

    def __init__(
        self,
        method: Literal["optimal", "monotone", "chimerge", "equal_freq", "equal_width"] = "optimal",
        bin_num_limit: int = 8,
        special_values: list | None = None,
        replace_col: bool = True,
        suffix: str = "_woe",
    ):
        self.method = method
        self.bin_num_limit = bin_num_limit
        self.special_values = special_values
        self.replace_col = replace_col
        self.suffix = suffix

        self.bins_: dict[str, pl.DataFrame] = {}
        self.feature_names_in_: list[str] = []
        self.iv_: dict[str, float] = {}

    def fit(self, X: pl.DataFrame | pl.LazyFrame, y) -> "WOETransformer":
        X = ensure_lazyframe(X)

        if not isinstance(y, pl.Series):
            y = pl.Series(name="target", values=y)

        df = X.with_columns(y.alias("_target_"))
        self.bins_ = woebin(df, y="_target_", method=self.method, bin_num_limit=self.bin_num_limit)

        self.feature_names_in_ = list(self.bins_.keys())
        self.iv_ = {feat: bins_df["total_iv"][0] for feat, bins_df in self.bins_.items()}

        return self

    def transform(self, X: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
        X = ensure_lazyframe(X)

        transformed = woebin_ply(X, self.bins_, replace_col=self.replace_col, suffix=self.suffix)

        return transformed.collect()

    def fit_transform(self, X, y=None, **fit_params):
        return self.fit(X, y).transform(X)

    def get_feature_names_out(self, input_features=None) -> list[str]:
        if self.replace_col:
            return self.feature_names_in_.copy()
        else:
            return [f"{feat}{self.suffix}" for feat in self.feature_names_in_]

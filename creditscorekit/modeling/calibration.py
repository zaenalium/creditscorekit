"""
Probability calibration for credit scoring models.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression as PlattLR


class IsotonicCalibrator(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible isotonic regression calibrator.

    Transforms raw model probabilities into calibrated probabilities
    using isotonic regression (non-parametric, monotonic).
    """

    def __init__(self, out_of_bounds: str = "clip"):
        self.out_of_bounds = out_of_bounds
        self.iso_: IsotonicRegression | None = None

    def fit(self, X: np.ndarray | pl.Series, y: np.ndarray | pl.Series) -> "IsotonicCalibrator":
        if isinstance(X, pl.Series):
            X = X.to_numpy()
        if isinstance(y, pl.Series):
            y = y.to_numpy()

        X = np.asarray(X).ravel()
        y = np.asarray(y).ravel()

        self.iso_ = IsotonicRegression(out_of_bounds=self.out_of_bounds)
        self.iso_.fit(X, y)
        return self

    def transform(self, X: np.ndarray | pl.Series) -> np.ndarray:
        if self.iso_ is None:
            raise RuntimeError("IsotonicCalibrator must be fitted before transform.")
        if isinstance(X, pl.Series):
            X = X.to_numpy()
        X = np.asarray(X).ravel()
        return self.iso_.predict(X)

    def fit_transform(
        self, X: np.ndarray | pl.Series, y: np.ndarray | pl.Series, **kwargs
    ) -> np.ndarray:
        return self.fit(X, y).transform(X)


class PlattCalibrator(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible Platt scaling (logistic) calibrator.

    Fits a logistic regression on raw model scores to produce
    calibrated probabilities. Also known as sigmoid scaling.
    """

    def __init__(self):
        self.platt_model_: PlattLR | None = None

    def fit(self, X: np.ndarray | pl.Series, y: np.ndarray | pl.Series) -> "PlattCalibrator":
        if isinstance(X, pl.Series):
            X = X.to_numpy()
        if isinstance(y, pl.Series):
            y = y.to_numpy()

        X = np.asarray(X).ravel()
        y = np.asarray(y).ravel()

        self.platt_model_ = PlattLR(solver="lbfgs")
        self.platt_model_.fit(X.reshape(-1, 1), y)
        return self

    def transform(self, X: np.ndarray | pl.Series) -> np.ndarray:
        if self.platt_model_ is None:
            raise RuntimeError("PlattCalibrator must be fitted before transform.")
        if isinstance(X, pl.Series):
            X = X.to_numpy()
        X = np.asarray(X).ravel()
        return self.platt_model_.predict_proba(X.reshape(-1, 1))[:, 1]

    def fit_transform(
        self, X: np.ndarray | pl.Series, y: np.ndarray | pl.Series, **kwargs
    ) -> np.ndarray:
        return self.fit(X, y).transform(X)

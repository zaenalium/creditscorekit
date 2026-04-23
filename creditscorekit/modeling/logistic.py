"""
Stepwise logistic regression with AIC/BIC/p-value criteria.
"""

from __future__ import annotations

from typing import Literal, List
import polars as pl
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator
from scipy.stats import chi2


def compute_aic(model: LogisticRegression, X: np.ndarray, y: np.ndarray) -> float:
    """Compute Akaike Information Criterion."""
    n, k = X.shape
    ll = model.score_samples(X).sum()
    return 2 * k - 2 * ll


def compute_bic(model: LogisticRegression, X: np.ndarray, y: np.ndarray) -> float:
    """Compute Bayesian Information Criterion."""
    n, k = X.shape
    ll = model.score_samples(X).sum()
    return k * np.log(n) - 2 * ll


def compute_p_values(model: LogisticRegression, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute p-values for logistic regression coefficients using Wald test."""
    pred_probs = model.predict_proba(X)[:, 1]
    W = np.diag(pred_probs * (1 - pred_probs))
    XtX_inv = np.linalg.inv(X.T @ W @ X)
    std_errors = np.sqrt(np.diag(XtX_inv))
    z_scores = model.coef_[0] / std_errors
    p_values = 2 * (1 - chi2.cdf(np.abs(z_scores), 1))
    return p_values


def stepwise_logistic(
    X: pl.DataFrame | pl.LazyFrame,
    y: str,
    criterion: Literal["aic", "bic", "pvalue"] = "aic",
    direction: Literal["forward", "backward", "both"] = "both",
    max_steps: int = 100,
    pvalue_threshold: float = 0.05,
    fit_intercept: bool = True,
    max_iter: int = 1000,
) -> tuple[LogisticRegression, list[str]]:
    """
    Stepwise logistic regression with Polars input support.

    Args:
        X: Input features (DataFrame or LazyFrame)
        y: Target column name
        criterion: Selection criterion ('aic', 'bic', 'pvalue')
        direction: Stepwise direction ('forward', 'backward', 'both')
        max_steps: Maximum number of steps
        pvalue_threshold: P-value threshold for inclusion (for 'pvalue' criterion)
        fit_intercept: Whether to fit intercept
        max_iter: Maximum iterations for logistic regression

    Returns:
        Tuple of (fitted model, selected feature names)
    """
    if isinstance(X, pl.LazyFrame):
        X = X.collect()

    # Extract target and features
    y_arr = X.select(y).to_numpy().ravel()
    feature_names = [col for col in X.columns if col != y]
    X_arr = X.select(feature_names).to_numpy()

    if direction == "backward":
        selected = feature_names.copy()
    else:
        selected = []

    best_score = np.inf
    steps = 0

    while steps < max_steps:
        improved = False
        current_indices = [feature_names.index(f) for f in selected]
        X_current = X_arr[:, current_indices] if selected else np.ones((X_arr.shape[0], 1))

        # Fit current model
        current_model = LogisticRegression(
            fit_intercept=fit_intercept, max_iter=max_iter, solver="lbfgs"
        )
        current_model.fit(X_current, y_arr)

        if criterion == "aic":
            current_score = compute_aic(current_model, X_current, y_arr)
        elif criterion == "bic":
            current_score = compute_bic(current_model, X_current, y_arr)
        else:  # pvalue
            if selected:
                p_values = compute_p_values(current_model, X_current, y_arr)
                current_score = max(p_values) if len(p_values) > 0 else np.inf
            else:
                current_score = np.inf

        # Try adding features (forward)
        if direction in ("forward", "both"):
            for feature in feature_names:
                if feature in selected:
                    continue

                candidate = selected + [feature]
                candidate_indices = [feature_names.index(f) for f in candidate]
                X_candidate = X_arr[:, candidate_indices]

                model = LogisticRegression(
                    fit_intercept=fit_intercept, max_iter=max_iter, solver="lbfgs"
                )
                model.fit(X_candidate, y_arr)

                if criterion == "aic":
                    score = compute_aic(model, X_candidate, y_arr)
                    if score < current_score and score < best_score:
                        best_score = score
                        selected = candidate
                        improved = True
                elif criterion == "bic":
                    score = compute_bic(model, X_candidate, y_arr)
                    if score < current_score and score < best_score:
                        best_score = score
                        selected = candidate
                        improved = True
                else:  # pvalue
                    p_values = compute_p_values(model, X_candidate, y_arr)
                    if max(p_values) < pvalue_threshold:
                        selected = candidate
                        improved = True

        # Try removing features (backward)
        if direction in ("backward", "both") and len(selected) > 0:
            for feature in selected.copy():
                candidate = [f for f in selected if f != feature]
                candidate_indices = [feature_names.index(f) for f in candidate] if candidate else []
                X_candidate = (
                    X_arr[:, candidate_indices] if candidate else np.ones((X_arr.shape[0], 1))
                )

                model = LogisticRegression(
                    fit_intercept=fit_intercept, max_iter=max_iter, solver="lbfgs"
                )
                model.fit(X_candidate, y_arr)

                if criterion == "aic":
                    score = compute_aic(model, X_candidate, y_arr)
                    if score < current_score and score < best_score:
                        best_score = score
                        selected = candidate
                        improved = True
                elif criterion == "bic":
                    score = compute_bic(model, X_candidate, y_arr)
                    if score < current_score and score < best_score:
                        best_score = score
                        selected = candidate
                        improved = True
                else:  # pvalue
                    if candidate:
                        p_values = compute_p_values(model, X_candidate, y_arr)
                        if max(p_values) < current_score:
                            selected = candidate
                            improved = True

        if not improved:
            break

        steps += 1

    # Fit final model
    final_indices = [feature_names.index(f) for f in selected]
    X_final = X_arr[:, final_indices] if selected else np.ones((X_arr.shape[0], 1))

    final_model = LogisticRegression(fit_intercept=fit_intercept, max_iter=max_iter, solver="lbfgs")
    final_model.fit(X_final, y_arr)

    return final_model, selected

"""
Model performance evaluation metrics.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.metrics import auc, roc_curve


def perf_eva(
    label: pl.Series | np.ndarray,
    pred: pl.Series | np.ndarray,
    title: str = "",
    plot: bool = True,
) -> dict:
    """
    Compute model performance metrics.

    Args:
        label: Binary target (0/1) as pl.Series or np.ndarray.
        pred: Predicted probabilities as pl.Series or np.ndarray.
        title: Optional title for plots.
        plot: If True, return plotly figure data.

    Returns:
        dict with keys: ks, auc, gini, roc_df, ks_df
    """
    if isinstance(label, pl.Series):
        label = label.to_numpy()
    if isinstance(pred, pl.Series):
        pred = pred.to_numpy()

    label = np.asarray(label)
    pred = np.asarray(pred)

    fpr, tpr, thresholds = roc_curve(label, pred)
    auc_val = auc(fpr, tpr)
    gini = 2 * auc_val - 1
    ks = float(np.max(tpr - fpr))

    roc_df = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thresholds.tolist()}

    ks_idx = int(np.argmax(tpr - fpr))
    ks_df = {
        "threshold": float(thresholds[ks_idx]),
        "tpr": float(tpr[ks_idx]),
        "fpr": float(fpr[ks_idx]),
        "ks": ks,
    }

    return {"ks": ks, "auc": float(auc_val), "gini": float(gini), "roc_df": roc_df, "ks_df": ks_df}

"""
Model performance evaluation metrics.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve, auc


def perf_eva(
    label: np.ndarray,
    pred: np.ndarray,
    title: str = "",
    plot: bool = True,
) -> dict:
    """
    Compute model performance metrics.
    """
    fpr, tpr, thresholds = roc_curve(label, pred)
    auc_val = auc(fpr, tpr)
    gini = 2 * auc_val - 1
    ks = np.max(tpr - fpr)

    roc_df = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "thresholds": thresholds.tolist()}

    ks_idx = np.argmax(tpr - fpr)
    ks_df = {"threshold": thresholds[ks_idx], "tpr": tpr[ks_idx], "fpr": fpr[ks_idx], "ks": ks}

    return {"ks": ks, "auc": auc_val, "gini": gini, "roc_df": roc_df, "ks_df": ks_df}

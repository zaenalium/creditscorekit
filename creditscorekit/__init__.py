"""
creditscorekit: Polars-native credit scoring and scorecard development toolkit.
"""

__version__ = "0.1.0"

from creditscorekit.utils.lazy_utils import ensure_lazyframe, collect_safe
from creditscorekit.preprocessing.missing import impute_missing, MissingImputer
from creditscorekit.preprocessing.outlier import cap_outliers, OutlierCapper
from creditscorekit.binning.woe_binning import woebin, woebin_ply
from creditscorekit.binning.bin_adjuster import woebin_adj
from creditscorekit.binning.monotone_binning import monotone_binning, get_monotonic_breaks
from creditscorekit.binning.chimerge import chimerge_binning, get_chimerge_breaks
from creditscorekit.binning.woe_transformer import WOETransformer
from creditscorekit.feature_selection.iv_filter import iv_filter
from creditscorekit.feature_selection.psi_filter import compute_psi, psi_filter
from creditscorekit.modeling.scorecard import scorecard, scorecard_ply
from creditscorekit.evaluation.metrics import perf_eva
from creditscorekit.evaluation.gains_table import gains_table
from creditscorekit.monitoring.drift import feature_drift
from creditscorekit.io.serializer import save_scorecard, load_scorecard

__all__ = [
    "ensure_lazyframe",
    "collect_safe",
    "impute_missing",
    "MissingImputer",
    "cap_outliers",
    "OutlierCapper",
    "woebin",
    "woebin_ply",
    "woebin_adj",
    "monotone_binning",
    "get_monotonic_breaks",
    "chimerge_binning",
    "get_chimerge_breaks",
    "WOETransformer",
    "iv_filter",
    "compute_psi",
    "psi_filter",
    "scorecard",
    "scorecard_ply",
    "perf_eva",
    "gains_table",
    "feature_drift",
    "save_scorecard",
    "load_scorecard",
]

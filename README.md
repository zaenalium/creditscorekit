# creditscorekit

Polars-native credit scoring and scorecard development toolkit for Python.

## Features

- ✅ 100% Polars-native implementation with lazy evaluation
- ✅ Full credit scorecard development workflow
- ✅ Sklearn-compatible transformers for pipeline integration
- ✅ WOE / IV binning, feature selection, model evaluation
- ✅ Production-ready for big data credit risk modeling

## Installation

```bash
pip install creditscorekit
```

## Quick Start

```python
import polars as pl
from creditscorekit import WOETransformer, iv_filter, scorecard

# Load data
df = pl.scan_parquet("credit_data.parquet")

# WOE Binning
woe = WOETransformer()
X_woe = woe.fit_transform(df, y=df["target"])

# Feature selection by IV
selected_features = iv_filter(woe.bins_)

# Build scorecard
card = scorecard(woe.bins_, logistic_model)

# Apply scorecard
scores = scorecard_ply(df, card)
```

## Modules

| Module | Description |
|--------|-------------|
| `preprocessing` | Missing value imputation, outlier capping |
| `binning` | WOE/IV binning, monotonic, ChiMerge algorithms |
| `feature_selection` | IV, VIF, PSI filtering |
| `modeling` | Scorecard point scaling, logistic regression |
| `evaluation` | KS, AUC, Gini, gains table, PSI |
| `monitoring` | Feature drift, stability tracking |

## License

MIT

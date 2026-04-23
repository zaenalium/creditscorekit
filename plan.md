***

````markdown
# 🏗️ Build Prompt: `creditscorekit` — Polars-Native Credit Scoring Python Package

## 🎯 Objective

Build a production-ready Python package named **`creditscorekit`** for end-to-end credit scorecard development.
The package must be **Polars-native** (using `pl.LazyFrame` as the primary data structure) for big data performance.
All core computations must use the **Polars expression API** (`pl.col(...)`) with lazy evaluation and query optimization.
The package must also expose **sklearn-compatible transformers** (`BaseEstimator`, `TransformerMixin`) that accept and return Polars DataFrames.

---

## 📐 Design Principles

1. **Polars-first**: All internal logic uses `pl.LazyFrame` / `pl.Expr`. Never use pandas internally.
2. **Lazy evaluation**: Defer `.collect()` as late as possible. Chain operations as lazy graphs.
3. **Sklearn-compatible**: Key transformers implement `fit(X, y)` / `transform(X)` / `fit_transform(X, y)`.
4. **Stateless functions + stateful transformers**: Pure functions for computation, classes for pipeline steps.
5. **Serializable**: All fitted objects must be serializable via `json` (scorecard bins/points) and `pickle` (transformers).
6. **Type-annotated**: Use full Python type hints throughout. Use `polars.DataFrame | polars.LazyFrame` as input types.
7. **No pandas dependency** in core modules. Pandas conversion only in optional `io` utilities.

---

## 📁 Package Structure

```
creditscorekit/
│
├── pyproject.toml
├── README.md
│
├── creditscorekit/
│   ├── __init__.py                  # Public API re-exports
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── validation.py            # Input validators, schema checkers
│   │   └── lazy_utils.py            # LazyFrame helpers: ensure_lazyframe(), collect_safe()
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── missing.py               # impute_missing() + MissingImputer transformer
│   │   └── outlier.py               # cap_outliers() + OutlierCapper transformer
│   │
│   ├── binning/
│   │   ├── __init__.py
│   │   ├── woe_binning.py           # woebin() core function
│   │   ├── monotone_binning.py      # Monotone WOE binning algorithm
│   │   ├── chimerge.py              # ChiMerge binning algorithm
│   │   ├── bin_adjuster.py          # woebin_adj() manual adjustment
│   │   └── woe_transformer.py       # WOETransformer sklearn class
│   │
│   ├── feature_selection/
│   │   ├── __init__.py
│   │   ├── iv_filter.py             # iv_filter() by Information Value
│   │   ├── vif_filter.py            # vif_filter() Variance Inflation Factor
│   │   └── psi_filter.py            # psi_filter() Population Stability Index
│   │
│   ├── modeling/
│   │   ├── __init__.py
│   │   ├── logistic.py              # stepwise_logistic() with AIC/BIC/p-value criterion
│   │   ├── scorecard.py             # scorecard() point scaling + scorecard_ply()
│   │   └── calibration.py           # isotonic / Platt scaling calibration
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── metrics.py               # perf_eva(): KS, Gini, AUC, ROC
│   │   ├── psi.py                   # perf_psi(): PSI for score/feature monitoring
│   │   ├── gains_table.py           # gains_table(): decile lift/gains table
│   │   └── report.py                # generate_report(): HTML + Excel output
│   │
│   ├── monitoring/
│   │   ├── __init__.py
│   │   ├── drift.py                 # feature_drift(): covariate shift detection
│   │   └── stability.py             # score_stability(): Gini/KS over time windows
│   │
│   └── io/
│       ├── __init__.py
│       ├── serializer.py            # save_scorecard() / load_scorecard() JSON + pickle
│       └── connectors.py            # read_parquet_lazy(), read_csv_lazy() wrappers
│
└── tests/
    ├── conftest.py                  # Shared fixtures: sample LazyFrames, bins dict
    ├── test_binning.py
    ├── test_woe_transformer.py
    ├── test_scorecard.py
    ├── test_evaluation.py
    └── test_pipeline.py
```

---

## 🔧 Module Specifications

### `utils/lazy_utils.py`

```python
def ensure_lazyframe(df: pl.DataFrame | pl.LazyFrame) -> pl.LazyFrame:
    """Convert DataFrame to LazyFrame if needed."""

def collect_safe(lf: pl.LazyFrame) -> pl.DataFrame:
    """Collect LazyFrame with error handling and schema validation."""
```

---

### `preprocessing/missing.py`

**Function:**
```python
def impute_missing(
    df: pl.LazyFrame,
    strategy: Literal["median", "mean", "mode", "constant", "woe_group"] = "median",
    fill_value: float | str | None = None,
    columns: list[str] | None = None,
) -> pl.LazyFrame:
    """
    Impute missing values using Polars lazy expressions.
    - Uses pl.col().fill_null() with pl.median() / pl.mean() expressions.
    - All operations must stay lazy (no .collect() inside).
    - Returns LazyFrame with same schema.
    """
```

**Transformer:**
```python
class MissingImputer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible transformer wrapping impute_missing().
    - fit(): compute fill statistics from training LazyFrame using .collect()
    - transform(): apply fill using stored statistics as Polars expressions
    - Accepts pl.DataFrame or pl.LazyFrame as input X
    - Returns pl.DataFrame
    """
```

---

### `preprocessing/outlier.py`

**Function:**
```python
def cap_outliers(
    df: pl.LazyFrame,
    method: Literal["iqr", "percentile", "std"] = "percentile",
    lower: float = 0.01,
    upper: float = 0.99,
    columns: list[str] | None = None,
) -> pl.LazyFrame:
    """
    Cap outliers using Polars lazy quantile expressions.
    - Compute quantile bounds lazily using pl.col().quantile()
    - Apply pl.col().clip(lower_bound, upper_bound)
    - Must stay fully lazy.
    """
```

---

### `binning/woe_binning.py`

This is the **core module** of the package. Mirror the API of R's `scorecard::woebin`.

**Main Function:**
```python
def woebin(
    df: pl.LazyFrame,
    y: str,
    x: list[str] | None = None,
    method: Literal["optimal", "monotone", "chimerge", "equal_freq", "equal_width"] = "optimal",
    bin_num_limit: int = 8,
    min_perc_fine_bin: float = 0.02,
    min_perc_coarse_bin: float = 0.05,
    stop_limit: float = 0.1,
    positive: str = "bad|1",
    special_values: list | None = None,
) -> dict[str, pl.DataFrame]:
    """
    Compute WOE bins for all features in x.

    Returns:
        dict mapping feature_name -> pl.DataFrame with columns:
        [variable, bin, count, count_distr, good, bad, badprob,
         woe, bin_iv, total_iv, breaks, is_special_values]

    Implementation notes:
    - Collect LazyFrame ONCE at the start using .collect()
    - Process each feature independently (parallelizable later)
    - Numeric features: use fine binning then coarse binning merge
    - Categorical features: group by category, compute event rates
    - WOE formula: ln(Distribution_of_Events / Distribution_of_Non_Events)
    - IV formula: sum((P_event - P_non_event) * WOE) per bin
    - Handle special_values as separate bin rows
    - Handle zero event/non-event counts with 0.5 adjustment (Laplace smoothing)
    """
```

**WOE Apply Function:**
```python
def woebin_ply(
    df: pl.LazyFrame,
    bins: dict[str, pl.DataFrame],
    replace_col: bool = True,
    suffix: str = "_woe",
) -> pl.LazyFrame:
    """
    Apply WOE transformation to df using bins dict.
    - Map each value to its WOE using pl.col().map_elements() or range join
    - For numeric: use interval lookup (cut-points)
    - For categorical: use join on category label
    - Returns LazyFrame with _woe columns added or replacing originals
    """
```

**Bin Adjustment:**
```python
def woebin_adj(
    df: pl.LazyFrame,
    y: str,
    bins: dict[str, pl.DataFrame],
    breaks_list: dict[str, list],
) -> dict[str, pl.DataFrame]:
    """
    Manually adjust bins by re-running woebin with user-defined breakpoints.
    breaks_list example: {"age": [25, 35, 45, 55], "income": [30000, 50000, 75000]}
    """
```

---

### `binning/woe_transformer.py`

```python
class WOETransformer(BaseEstimator, TransformerMixin):
    """
    Sklearn-compatible WOE encoder for use in Pipeline.

    Parameters:
        method: binning method (see woebin)
        bin_num_limit: max number of bins
        special_values: list of special values to bin separately

    Fitted attributes:
        bins_: dict[str, pl.DataFrame] — fitted bins per feature
        feature_names_in_: list[str]
        iv_: dict[str, float] — IV per feature

    Methods:
        fit(X: pl.DataFrame | pl.LazyFrame, y: pl.Series | np.ndarray)
        transform(X: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame
        fit_transform(X, y) -> pl.DataFrame
        get_feature_names_out() -> list[str]
    """
```

---

### `feature_selection/iv_filter.py`

```python
def iv_filter(
    bins: dict[str, pl.DataFrame],
    min_iv: float = 0.02,
    max_iv: float = 0.5,
) -> list[str]:
    """
    Return list of feature names passing IV threshold.
    IV interpretation:
        < 0.02  → useless
        0.02–0.1 → weak
        0.1–0.3 → medium
        0.3–0.5 → strong
        > 0.5   → suspicious (possible overfitting)
    """
```

---

### `feature_selection/psi_filter.py`

```python
def compute_psi(
    base: pl.LazyFrame,
    compare: pl.LazyFrame,
    columns: list[str],
    bins: dict[str, pl.DataFrame] | None = None,
    buckets: int = 10,
) -> pl.DataFrame:
    """
    Compute PSI for each feature between base and compare datasets.
    PSI formula: sum((Actual% - Expected%) * ln(Actual% / Expected%))
    PSI thresholds:
        < 0.1  → no shift
        0.1–0.2 → moderate shift
        > 0.2  → significant shift (flag for removal/retraining)
    Returns pl.DataFrame with columns: [feature, psi, status]
    """

def psi_filter(
    psi_df: pl.DataFrame,
    threshold: float = 0.2,
) -> list[str]:
    """Return feature names where PSI < threshold (stable features)."""
```

---

### `modeling/scorecard.py`

Mirror R's `scorecard::scorecard()` and `scorecard::scorecard_ply()`.

```python
def scorecard(
    bins: dict[str, pl.DataFrame],
    model,  # fitted sklearn LogisticRegression
    xcolumns: list[str] | None = None,
    points0: int = 600,
    odds0: float = 1 / 19,
    pdo: int = 50,
) -> dict[str, pl.DataFrame]:
    """
    Convert logistic regression coefficients to integer scorecard points.

    Scaling formula:
        Factor = PDO / log(2)
        Offset = Points0 - Factor * log(Odds0)
        Score_i = (β_i * WOE_i + α/n) * (-Factor) + Offset/n

    Returns:
        dict mapping feature_name -> pl.DataFrame with columns:
        [variable, bin, points]
        Plus a "basepoints" key with the base score DataFrame.
    """

def scorecard_ply(
    df: pl.LazyFrame,
    card: dict[str, pl.DataFrame],
    only_total_score: bool = True,
    print_step: int = 0,
) -> pl.LazyFrame:
    """
    Apply scorecard to df to produce final credit scores.
    - Map each feature's value to its scorecard points
    - Sum all feature points + base points = total score
    - If only_total_score=False, return individual feature scores too
    - Must use Polars lazy join/map for performance
    """
```

---

### `evaluation/metrics.py`

```python
def perf_eva(
    label: pl.Series | np.ndarray,
    pred: pl.Series | np.ndarray,
    title: str = "",
    plot: bool = True,
) -> dict:
    """
    Compute model performance metrics.
    Returns dict with keys: ks, auc, gini, roc_df, ks_df
    - KS: max(TPR - FPR) across thresholds
    - Gini: 2 * AUC - 1
    - If plot=True: render Plotly figure with KS and ROC curves
    """
```

---

### `evaluation/gains_table.py`

```python
def gains_table(
    df: pl.LazyFrame,
    score_col: str,
    label_col: str,
    n_bins: int = 10,
    ascending: bool = False,
) -> pl.DataFrame:
    """
    Compute decile-level gains table using Polars lazy operations.
    Output columns:
    [bin, score_min, score_max, count, count_pct,
     bad, bad_rate, cumulative_bad_rate, good, lift, ks]
    - Use pl.col(score_col).qcut(n_bins) for binning
    - All aggregations must use Polars group_by lazy operations
    """
```

---

### `monitoring/drift.py`

```python
def feature_drift(
    base_df: pl.LazyFrame,
    current_df: pl.LazyFrame,
    features: list[str],
    method: Literal["psi", "ks", "wasserstein"] = "psi",
    bins: dict[str, pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """
    Detect feature-level distribution drift between base and current period.
    Returns pl.DataFrame with columns: [feature, statistic, p_value, status]
    status: "stable" | "warning" | "drift"
    """
```

---

### `io/serializer.py`

```python
def save_scorecard(
    card: dict[str, pl.DataFrame],
    path: str,
    format: Literal["json", "parquet", "pickle"] = "json",
) -> None:
    """Serialize scorecard dict to file."""

def load_scorecard(
    path: str,
    format: Literal["json", "parquet", "pickle"] = "json",
) -> dict[str, pl.DataFrame]:
    """Load scorecard dict from file."""
```

---

## 🧪 Test Fixtures (`tests/conftest.py`)

```python
@pytest.fixture
def sample_credit_lazy() -> pl.LazyFrame:
    """
    Generate synthetic credit dataset as LazyFrame.
    Columns: age (int), income (float), loan_amount (float),
             employment_years (int), num_defaults (int),
             education (str), purpose (str), target (int 0/1)
    ~10_000 rows, ~10% bad rate
    """

@pytest.fixture
def sample_bins(sample_credit_lazy) -> dict[str, pl.DataFrame]:
    """Pre-fitted bins dict using woebin() on sample_credit_lazy."""
```

---

## 📦 `pyproject.toml` Dependencies

```toml
[project]
name = "creditscorekit"
version = "0.1.0"
requires-python = ">=3.10"

dependencies = [
    "polars>=0.20.0",
    "scikit-learn>=1.3.0",
    "numpy>=1.24.0",
    "plotly>=5.0.0",
    "scipy>=1.10.0",
    "openpyxl>=3.1.0",       # Excel report output
    "jinja2>=3.1.0",          # HTML report templating
]

[project.optional-dependencies]
dev = ["pytest", "pytest-cov", "ruff", "mypy"]
io  = ["pyarrow>=14.0.0", "connectorx>=0.3.0"]
```

---

## ✅ Implementation Order

Implement modules in this sequence to enable incremental testing:

1. `utils/lazy_utils.py` — foundation helpers
2. `preprocessing/missing.py` + `outlier.py` — data cleaning
3. `binning/woe_binning.py` — core WOE/IV engine (most critical)
4. `binning/woe_transformer.py` — sklearn wrapper for pipeline
5. `feature_selection/iv_filter.py` + `psi_filter.py` — variable selection
6. `modeling/scorecard.py` — point scaling + score application
7. `evaluation/metrics.py` + `gains_table.py` — performance validation
8. `monitoring/drift.py` — production monitoring
9. `io/serializer.py` — persistence layer
10. `tests/` — unit tests for each module using `conftest.py` fixtures

---

## 🚫 Constraints

- Do NOT use `pandas` in any core module (`binning`, `modeling`, `evaluation`, `monitoring`)
- Do NOT call `.collect()` inside lazy pipeline functions — only at boundaries
- Do NOT use Python `for` loops over rows — always use Polars expressions
- All `pl.col().map_elements()` calls must specify `return_dtype` explicitly
- All sklearn transformers must implement `get_params()` and `set_params()` correctly (inherited from `BaseEstimator` and `TransformerMixin`)
````


***
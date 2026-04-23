"""
Test cases for evaluation metrics, gains table, PSI, and report.
"""

from pathlib import Path

import numpy as np
import polars as pl

from creditscorekit.evaluation.gains_table import gains_table
from creditscorekit.evaluation.metrics import perf_eva
from creditscorekit.evaluation.psi import perf_psi
from creditscorekit.evaluation.report import generate_report


class TestPerfEva:
    """Tests for perf_eva metrics function."""

    def test_basic_metrics(self):
        """Test basic KS, AUC, Gini computation."""
        np.random.seed(42)
        label = np.random.binomial(1, 0.3, 1000)
        pred = np.random.uniform(0, 1, 1000)

        result = perf_eva(label, pred, plot=False)

        assert "ks" in result
        assert "auc" in result
        assert "gini" in result
        assert "roc_df" in result
        assert "ks_df" in result

        assert 0 <= result["ks"] <= 1
        assert 0 <= result["auc"] <= 1
        assert -1 <= result["gini"] <= 1
        assert abs(result["gini"] - (2 * result["auc"] - 1)) < 1e-10

    def test_perfect_prediction(self):
        """Test with perfect separation."""
        label = np.array([0, 0, 0, 1, 1, 1])
        pred = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

        result = perf_eva(label, pred, plot=False)

        assert result["auc"] == 1.0
        assert result["gini"] == 1.0
        assert result["ks"] == 1.0

    def test_polars_series_input(self):
        """Test with Polars Series input."""
        label = pl.Series("target", [0, 0, 0, 1, 1, 1])
        pred = pl.Series("pred", [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

        result = perf_eva(label, pred, plot=False)

        assert result["auc"] == 1.0

    def test_roc_df_structure(self):
        """Test ROC DataFrame structure."""
        np.random.seed(42)
        label = np.random.binomial(1, 0.3, 100)
        pred = np.random.uniform(0, 1, 100)

        result = perf_eva(label, pred, plot=False)

        roc = result["roc_df"]
        assert len(roc["fpr"]) == len(roc["tpr"])
        assert len(roc["fpr"]) == len(roc["thresholds"])


class TestGainsTable:
    """Tests for gains_table function."""

    def test_basic_gains(self, sample_credit_lazy):
        """Test basic gains table computation."""
        from sklearn.linear_model import LogisticRegression

        from creditscorekit.binning.woe_binning import woebin, woebin_ply

        bins = woebin(sample_credit_lazy, y="target", bin_num_limit=5)
        transformed = woebin_ply(sample_credit_lazy, bins, replace_col=False).collect()
        feature_cols = [c for c in transformed.columns if c.endswith("_woe")]

        model = LogisticRegression()
        X = transformed.select(feature_cols).to_numpy()
        y = transformed.select("target").to_numpy().ravel()
        model.fit(X, y)

        scores = model.predict_proba(X)[:, 1]
        df = transformed.with_columns(pl.Series("score", scores))

        gt = gains_table(df.lazy(), "score", "target", n_bins=5)

        assert isinstance(gt, pl.DataFrame)
        required_cols = [
            "bin",
            "score_min",
            "score_max",
            "count",
            "count_pct",
            "bad",
            "bad_rate",
            "cumulative_bad_rate",
            "good",
            "lift",
            "ks",
        ]
        assert all(col in gt.columns for col in required_cols)
        assert len(gt) == 5

    def test_gains_sum_to_total(self, sample_credit_lazy):
        """Test that counts sum to total."""
        df = sample_credit_lazy.collect()
        df = df.with_columns(pl.Series("score", np.random.uniform(0, 1, len(df))))

        gt = gains_table(df.lazy(), "score", "target", n_bins=10)

        assert abs(gt["count"].sum() - len(df)) < 1


class TestPerfPsi:
    """Tests for perf_psi function."""

    def test_identical_distributions(self):
        """PSI should be ~0 for identical distributions."""
        np.random.seed(42)
        base = pl.DataFrame({"score": np.random.normal(0.5, 0.1, 10000)}).lazy()
        compare = pl.DataFrame({"score": np.random.normal(0.5, 0.1, 10000)}).lazy()

        result = perf_psi(base, compare, "score")

        assert result["psi"] < 0.1
        assert result["status"] == "stable"
        assert isinstance(result["psi_df"], pl.DataFrame)

    def test_shifted_distributions(self):
        """PSI should detect significant shift."""
        np.random.seed(42)
        base = pl.DataFrame({"score": np.random.normal(0.3, 0.1, 10000)}).lazy()
        compare = pl.DataFrame({"score": np.random.normal(0.7, 0.1, 10000)}).lazy()

        result = perf_psi(base, compare, "score")

        assert result["psi"] > 0.2
        assert result["status"] == "significant"

    def test_psi_df_structure(self):
        """Test PSI detail DataFrame structure."""
        np.random.seed(42)
        base = pl.DataFrame({"score": np.random.uniform(0, 1, 1000)}).lazy()
        compare = pl.DataFrame({"score": np.random.uniform(0, 1, 1000)}).lazy()

        result = perf_psi(base, compare, "score", n_bins=5)

        psi_df = result["psi_df"]
        assert "bin_idx" in psi_df.columns
        assert "psi_bin" in psi_df.columns
        assert "base_pct" in psi_df.columns
        assert "compare_pct" in psi_df.columns


class TestGenerateReport:
    """Tests for generate_report function."""

    def test_html_report(self, tmp_path):
        """Test HTML report generation."""
        np.random.seed(42)
        label = np.random.binomial(1, 0.3, 100)
        pred = np.random.uniform(0, 1, 100)

        output = str(tmp_path / "test_report")
        result = generate_report(label, pred, output_path=output, formats=["html"])

        assert "metrics" in result
        assert "files" in result
        assert len(result["files"]) == 1
        assert result["files"][0].endswith(".html")
        assert Path(result["files"][0]).exists()

    def test_excel_report(self, tmp_path):
        """Test Excel report generation."""
        np.random.seed(42)
        label = np.random.binomial(1, 0.3, 100)
        pred = np.random.uniform(0, 1, 100)

        output = str(tmp_path / "test_report")
        result = generate_report(label, pred, output_path=output, formats=["excel"])

        assert len(result["files"]) == 1
        assert result["files"][0].endswith(".xlsx")
        assert Path(result["files"][0]).exists()

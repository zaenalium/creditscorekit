"""
End-to-end pipeline integration tests.
"""

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from creditscorekit.binning.woe_binning import woebin, woebin_ply
from creditscorekit.binning.woe_transformer import WOETransformer
from creditscorekit.evaluation.gains_table import gains_table
from creditscorekit.evaluation.metrics import perf_eva
from creditscorekit.evaluation.psi import perf_psi
from creditscorekit.feature_selection.iv_filter import iv_filter
from creditscorekit.io.serializer import load_scorecard, save_scorecard
from creditscorekit.modeling.calibration import IsotonicCalibrator, PlattCalibrator
from creditscorekit.modeling.scorecard import scorecard, scorecard_ply
from creditscorekit.monitoring.drift import feature_drift
from creditscorekit.preprocessing.missing import MissingImputer, impute_missing
from creditscorekit.preprocessing.outlier import OutlierCapper, cap_outliers


class TestEndToEndPipeline:
    """Full pipeline: raw data -> preprocessing -> binning -> model -> scorecard -> evaluation."""

    def test_full_pipeline(self, sample_credit_lazy):
        """Test complete credit scoring pipeline."""
        df = sample_credit_lazy

        # Step 1: Impute missing values
        df_imputed = impute_missing(df, strategy="median")
        assert isinstance(df_imputed, pl.LazyFrame)

        # Step 2: Cap outliers
        df_capped = cap_outliers(df_imputed, method="percentile", lower=0.01, upper=0.99)
        assert isinstance(df_capped, pl.LazyFrame)

        # Step 3: WOE binning
        numeric_features = ["age", "income", "loan_amount", "employment_years", "num_defaults"]
        bins = woebin(df_capped, y="target", x=numeric_features, bin_num_limit=5)
        assert len(bins) == len(numeric_features)

        # Step 4: Feature selection by IV
        selected = iv_filter(bins, min_iv=0.01, max_iv=0.8)
        assert len(selected) > 0

        # Step 5: WOE transformation
        filtered_bins = {k: v for k, v in bins.items() if k in selected}
        df_woe = woebin_ply(df_capped, filtered_bins, replace_col=False)
        assert isinstance(df_woe, pl.LazyFrame)

        # Step 6: Train logistic regression
        transformed = df_woe.collect()
        feature_cols = [c for c in transformed.columns if c.endswith("_woe")]
        X = transformed.select(feature_cols).to_numpy()
        y = transformed.select("target").to_numpy().ravel()

        model = LogisticRegression(max_iter=1000)
        model.fit(X, y)
        assert hasattr(model, "coef_")

        # Step 7: Build scorecard
        card = scorecard(filtered_bins, model, xcolumns=selected)
        assert "basepoints" in card

        # Step 8: Apply scorecard
        scores = scorecard_ply(df_capped, card).collect()
        assert "score" in scores.columns
        assert len(scores) == len(sample_credit_lazy.collect())

        # Step 9: Evaluate
        pred = model.predict_proba(X)[:, 1]
        metrics = perf_eva(y, pred, plot=False)
        assert 0 <= metrics["auc"] <= 1

        # Step 10: Gains table
        df_with_scores = scores.with_columns(pl.Series("pred_prob", pred))
        gt = gains_table(df_with_scores.lazy(), "pred_prob", "target", n_bins=5)
        assert len(gt) > 0

    def test_missing_imputer_transformer(self, sample_credit_lazy):
        """Test MissingImputer sklearn transformer in pipeline."""
        imputer = MissingImputer(strategy="median", columns=["age", "income"])
        df = sample_credit_lazy.collect()

        imputer.fit(df)
        result = imputer.transform(df)

        assert isinstance(result, pl.DataFrame)
        assert len(result) == len(df)

    def test_outlier_capper_transformer(self, sample_credit_lazy):
        """Test OutlierCapper sklearn transformer in pipeline."""
        capper = OutlierCapper(method="percentile", lower=0.01, upper=0.99)
        df = sample_credit_lazy.collect()

        capper.fit(df)
        result = capper.transform(df)

        assert isinstance(result, pl.DataFrame)

    def test_woe_transformer_in_pipeline(self, sample_credit_lazy):
        """Test WOETransformer sklearn transformer."""
        numeric_features = ["age", "income", "loan_amount"]
        transformer = WOETransformer(bin_num_limit=5)

        df = sample_credit_lazy.collect()
        transformer.fit(df[numeric_features], df["target"])
        result = transformer.transform(df[numeric_features])

        assert isinstance(result, pl.DataFrame)
        assert len(result.columns) == len(numeric_features)

    def test_calibration(self):
        """Test probability calibration."""
        np.random.seed(42)
        y = np.random.binomial(1, 0.3, 1000)
        raw_probs = np.random.uniform(0, 1, 1000)

        iso = IsotonicCalibrator()
        calibrated = iso.fit_transform(raw_probs, y)
        assert len(calibrated) == len(raw_probs)
        assert np.all(calibrated >= 0) and np.all(calibrated <= 1)

        platt = PlattCalibrator()
        calibrated_p = platt.fit_transform(raw_probs, y)
        assert len(calibrated_p) == len(raw_probs)

    def test_scorecard_serialization(self, sample_credit_lazy, sample_bins, tmp_path):
        """Test scorecard save/load round-trip."""
        transformed = woebin_ply(sample_credit_lazy, sample_bins, replace_col=False).collect()
        feature_cols = [c for c in transformed.columns if c.endswith("_woe")]

        X = transformed.select(feature_cols).to_numpy()
        y = transformed.select("target").to_numpy().ravel()

        model = LogisticRegression()
        model.fit(X, y)

        card = scorecard(sample_bins, model, xcolumns=[c.replace("_woe", "") for c in feature_cols])

        path = str(tmp_path / "card.json")
        save_scorecard(card, path, format="json")
        loaded = load_scorecard(path, format="json")

        assert set(card.keys()) == set(loaded.keys())
        for key in card:
            if key == "basepoints":
                assert card[key]["points"][0] == loaded[key]["points"][0]

    def test_psi_monitoring(self, sample_credit_lazy):
        """Test PSI-based monitoring between two periods."""
        df = sample_credit_lazy.collect()

        # Simulate two periods
        base = df.sample(fraction=0.5, seed=42).lazy()
        compare = df.sample(fraction=0.5, seed=123).lazy()

        result = perf_psi(base, compare, "income", n_bins=5)
        assert "psi" in result
        assert "status" in result

    def test_feature_drift(self, sample_credit_lazy):
        """Test feature drift detection."""
        df = sample_credit_lazy.collect()

        base = df.sample(fraction=0.5, seed=42).lazy()
        current = df.sample(fraction=0.5, seed=123).lazy()

        drift = feature_drift(base, current, ["age", "income"], method="ks")
        assert isinstance(drift, pl.DataFrame)
        assert "feature" in drift.columns
        assert "statistic" in drift.columns

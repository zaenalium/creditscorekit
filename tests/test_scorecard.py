"""
Test cases for scorecard functionality.
"""

import polars as pl
from sklearn.linear_model import LogisticRegression

from creditscorekit.binning.woe_binning import woebin_ply
from creditscorekit.modeling.scorecard import scorecard, scorecard_ply


def _fit_model(sample_credit_lazy, sample_bins):
    """Helper to fit a logistic model on WOE-transformed features."""
    transformed = woebin_ply(sample_credit_lazy, sample_bins, replace_col=False).collect()
    feature_cols = [col for col in transformed.columns if col.endswith("_woe")]

    X = transformed.select(feature_cols).to_numpy()
    y = transformed.select("target").to_numpy().ravel()

    model = LogisticRegression()
    model.fit(X, y)

    return model, feature_cols


def test_scorecard_basic(sample_credit_lazy, sample_bins):
    """Test basic scorecard creation."""
    model, feature_cols = _fit_model(sample_credit_lazy, sample_bins)

    card = scorecard(sample_bins, model, xcolumns=[c.replace("_woe", "") for c in feature_cols])

    assert isinstance(card, dict)
    assert "basepoints" in card

    for feat, score_df in card.items():
        if feat == "basepoints":
            assert "points" in score_df.columns
        else:
            assert isinstance(score_df, pl.DataFrame)
            required_cols = ["variable", "bin", "points"]
            assert all(col in score_df.columns for col in required_cols)
            assert score_df["variable"][0] == feat


def test_scorecard_scaling(sample_credit_lazy, sample_bins):
    """Test scorecard with custom scaling parameters."""
    model, feature_cols = _fit_model(sample_credit_lazy, sample_bins)

    card = scorecard(
        sample_bins,
        model,
        xcolumns=[c.replace("_woe", "") for c in feature_cols],
        points0=500,
        odds0=1 / 10,
        pdo=30,
    )

    assert isinstance(card, dict)
    assert "basepoints" in card
    base_points = card["basepoints"]["points"][0]
    assert isinstance(base_points, int)
    assert base_points != 600  # Should differ from default


def test_scorecard_ply_basic(sample_credit_lazy, sample_bins):
    """Test scorecard application to produce credit scores."""
    model, feature_cols = _fit_model(sample_credit_lazy, sample_bins)

    card = scorecard(sample_bins, model, xcolumns=[c.replace("_woe", "") for c in feature_cols])

    scores = scorecard_ply(sample_credit_lazy, card).collect()

    assert isinstance(scores, pl.DataFrame)
    assert "score" in scores.columns
    assert len(scores) == len(sample_credit_lazy.collect())
    assert scores["score"].is_not_nan().all()
    assert (scores["score"] > 0).all()


def test_scorecard_ply_with_feature_scores(sample_credit_lazy, sample_bins):
    """Test scorecard with individual feature scores included."""
    model, feature_cols = _fit_model(sample_credit_lazy, sample_bins)

    card = scorecard(sample_bins, model, xcolumns=[c.replace("_woe", "") for c in feature_cols])

    scores = scorecard_ply(sample_credit_lazy, card, only_total_score=False).collect()

    assert "score" in scores.columns
    for feat in card:
        if feat == "basepoints":
            continue
        assert f"{feat}_score" in scores.columns


def test_scorecard_consistency(sample_credit_lazy, sample_bins):
    """Test scorecard produces consistent scores."""
    model, feature_cols = _fit_model(sample_credit_lazy, sample_bins)

    card = scorecard(sample_bins, model, xcolumns=[c.replace("_woe", "") for c in feature_cols])

    scores1 = scorecard_ply(sample_credit_lazy, card).collect()
    scores2 = scorecard_ply(sample_credit_lazy, card).collect()

    assert scores1["score"].equals(scores2["score"])

"""
Scorecard point scaling and application.
"""

from __future__ import annotations

import math
import polars as pl

from creditscorekit.utils.lazy_utils import ensure_lazyframe


def scorecard(
    bins: dict[str, pl.DataFrame],
    model,
    xcolumns: list[str] | None = None,
    points0: int = 600,
    odds0: float = 1 / 19,
    pdo: int = 50,
) -> dict[str, pl.DataFrame]:
    # Validate model interface
    if not hasattr(model, "coef_") or not hasattr(model, "intercept_"):
        raise ValueError(
            "Model must have coef_ and intercept_ attributes (sklearn LogisticRegression compatible)"
        )

    # Use xcolumns if provided, otherwise use feature_names_in_
    if xcolumns is None:
        if not hasattr(model, "feature_names_in_"):
            raise ValueError(
                "Model must have feature_names_in_ attribute OR xcolumns must be provided explicitly"
            )
        xcolumns = model.feature_names_in_
    """
    Convert logistic regression coefficients to integer scorecard points.
    """
    factor = pdo / math.log(2)
    offset = points0 - factor * math.log(odds0)

    coef_dict = dict(zip(xcolumns, model.coef_[0]))
    intercept = model.intercept_[0]
    n_features = len(coef_dict)

    card = {}
    base_points = round(offset + intercept * (-factor) / n_features)
    card["basepoints"] = pl.DataFrame(
        {"variable": ["base_points"], "bin": ["base"], "points": [base_points]}
    )

    for feat, bin_df in bins.items():
        if feat not in coef_dict:
            continue
        beta = coef_dict[feat]

        bin_points = bin_df.with_columns(
            ((pl.col("woe") * beta + intercept / n_features) * (-factor) + offset / n_features)
            .round(0)
            .cast(pl.Int32)
            .alias("points")
        ).select("variable", "bin", "points")

        card[feat] = bin_points

    return card


def scorecard_ply(
    df: pl.LazyFrame,
    card: dict[str, pl.DataFrame],
    only_total_score: bool = True,
    print_step: int = 0,
) -> pl.LazyFrame:
    """
    Apply scorecard to df to produce final credit scores.
    """
    df = ensure_lazyframe(df)

    point_exprs = []
    for feat, card_df in card.items():
        if feat == "basepoints":
            continue

        point_map = dict(zip(card_df["bin"].cast(str), card_df["points"]))
        point_expr = (
            pl.col(feat)
            .cast(str)
            .replace_strict(point_map, default=0)
            .cast(pl.Int32)
            .alias(f"{feat}_score")
        )
        point_exprs.append(point_expr)

    total_expr = pl.sum_horizontal(point_exprs) + card["basepoints"]["points"][0]

    if only_total_score:
        return df.with_columns(total_expr.alias("score"))
    else:
        return df.with_columns(point_exprs).with_columns(total_expr.alias("score"))

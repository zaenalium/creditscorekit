"""
Scorecard serialization utilities.
"""

from __future__ import annotations

from typing import Literal
import json
import pickle
import polars as pl


def save_scorecard(
    card: dict[str, pl.DataFrame],
    path: str,
    format: Literal["json", "parquet", "pickle"] = "json",
) -> None:
    """Serialize scorecard dict to file."""
    if format == "pickle":
        with open(path, "wb") as f:
            pickle.dump(card, f)
    elif format == "json":
        json_card = {}
        for key, df in card.items():
            json_card[key] = df.to_dict(as_series=False)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(json_card, f)
    elif format == "parquet":
        for key, df in card.items():
            df.write_parquet(f"{path}_{key}.parquet")
    else:
        raise ValueError(f"Unsupported format: {format}")


def load_scorecard(
    path: str,
    format: Literal["json", "parquet", "pickle"] = "json",
) -> dict[str, pl.DataFrame]:
    """Load scorecard dict from file."""
    if format == "pickle":
        with open(path, "rb") as f:
            return pickle.load(f)
    elif format == "json":
        with open(path, "r", encoding="utf-8") as f:
            json_card = json.load(f)
        return {key: pl.DataFrame(val) for key, val in json_card.items()}
    else:
        raise ValueError(f"Unsupported format: {format}")

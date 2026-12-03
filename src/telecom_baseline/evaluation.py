from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def regression_metrics(
    actual: np.ndarray | pd.Series,
    predicted: np.ndarray | pd.Series,
    *,
    include_wape: bool = False,
) -> dict[str, float | int | None]:
    actual_array = np.asarray(actual, dtype="float64")
    predicted_array = np.asarray(predicted, dtype="float64")
    valid = np.isfinite(actual_array) & np.isfinite(predicted_array)
    actual_array = actual_array[valid]
    predicted_array = predicted_array[valid]
    if not len(actual_array):
        return {"rows": 0, "mae": None, "rmse": None}

    errors = predicted_array - actual_array
    result: dict[str, float | int | None] = {
        "rows": len(actual_array),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
    }
    if include_wape:
        denominator = np.sum(np.abs(actual_array))
        result["wape"] = float(np.sum(np.abs(errors)) / denominator) if denominator > 0 else None
    return result


def ranking_metrics(target: np.ndarray, predictions: np.ndarray) -> dict[str, float | int]:
    target_array = np.asarray(target)
    prediction_matrix = np.asarray(predictions)
    if prediction_matrix.ndim != 2:
        raise ValueError("Predictions must be a two-dimensional matrix")
    if len(target_array) != len(prediction_matrix):
        raise ValueError("Target and prediction row counts differ")

    hits = prediction_matrix == target_array[:, None]
    top_k = prediction_matrix.shape[1]
    reciprocal_ranks = np.zeros(len(target_array), dtype="float64")
    hit_rows = hits.any(axis=1)
    reciprocal_ranks[hit_rows] = 1.0 / (hits[hit_rows].argmax(axis=1) + 1)
    return {
        "rows": len(target_array),
        "top_1_accuracy": float(hits[:, 0].mean()),
        f"top_{top_k}_accuracy": float(hit_rows.mean()),
        "mrr": float(reciprocal_ranks.mean()),
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            payload, file, ensure_ascii=False, indent=2, default=_json_default, allow_nan=False
        )
        file.write("\n")

"""Общие метрики регрессии и ранжирования.

Функции не управляют временным split и не выбирают строки для сравнения моделей: это ответственность
вызывающего эксперимента. Одинаковые входные строки обязательны для корректного сравнения бейзлайна
и ML-модели.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(
    actual: np.ndarray | pd.Series,
    predicted: np.ndarray | pd.Series,
    *,
    include_wape: bool = False,
) -> dict[str, float | int | None]:
    """Вычисляет MAE, RMSE и при необходимости WAPE.

    Args:
        actual: Фактические числовые значения.
        predicted: Прогнозы в той же единице измерения и на тех же позициях.
        include_wape: Добавить ``sum(abs(predicted - actual)) / sum(abs(actual))``.

    Returns:
        Словарь с числом оставшихся строк и метриками. Меньшие MAE/RMSE/WAPE означают лучший
        прогноз. Если после фильтрации не остаётся строк, возвращаются только ``rows=0``,
        ``mae=None`` и ``rmse=None``. Для непустого входа WAPE равен ``None`` при нулевом
        знаменателе.

    Перед расчётом отбрасываются позиции, где хотя бы одно значение не является конечным числом.
    Прогнозы здесь не ограничиваются нулём и не преобразуются иначе.
    """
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
    """Вычисляет Top-1, Top-K и MRR для матрицы ранжированных идентификаторов.

    Args:
        target: Вектор правильных идентификаторов длины ``N``.
        predictions: Матрица формы ``N x K``; столбец 0 содержит первый прогноз. Значение ``-1``
            зарезервировано для отсутствующего кандидата.

    Returns:
        Словарь с ``rows``, ``top_1_accuracy``, ``top_{K}_accuracy`` и ``mrr``. Для MRR
        используется только первое совпадение: его вклад равен ``1 / rank``. В отличие от
        регрессионных метрик, большие значения лучше.

    Raises:
        ValueError: Если прогноз не двумерный или число строк не совпадает с таргетом.
    """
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

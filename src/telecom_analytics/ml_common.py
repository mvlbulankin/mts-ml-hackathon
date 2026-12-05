"""Общая конфигурация CatBoost и подготовка матрицы признаков.

Модуль фиксирует одинаковые depth, learning rate и loss для регрессионных экспериментов. Здесь нет
подбора гиперпараметров, обучения препроцессоров или сохранения моделей.
"""

from __future__ import annotations

import pandas as pd
from catboost import CatBoostRegressor

REGRESSION_PARAMETERS = {
    "depth": 6,
    "learning_rate": 0.05,
    "loss_function": "RMSE",
}


def catboost_regression_metadata(seed: int, iterations: int) -> dict:
    """Возвращает конфигурацию регрессора для включения в машинно-читаемый отчёт.

    Args:
        seed: Зафиксированный random seed эксперимента.
        iterations: Число деревьев, переданное вызывающей функцией.

    Returns:
        Новый словарь с seed, iterations и значениями из ``REGRESSION_PARAMETERS``.
    """
    return {"seed": seed, "iterations": iterations, **REGRESSION_PARAMETERS}


def make_catboost_regressor(seed: int, iterations: int) -> CatBoostRegressor:
    """Создаёт ещё не обученный CatBoostRegressor с общей конфигурацией.

    ``verbose=False`` отключает обучающий вывод, а ``allow_writing_files=False`` запрещает служебные
    файлы CatBoost. Early stopping по validation не настраивается.
    """
    return CatBoostRegressor(
        iterations=iterations,
        **REGRESSION_PARAMETERS,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )


def categorical_matrix(
    features: pd.DataFrame, feature_names: list[str], categorical_features: list[str]
) -> pd.DataFrame:
    """Выбирает столбцы модели и нормализует только категориальные признаки.

    Args:
        features: Исходный DataFrame, содержащий все ``feature_names``.
        feature_names: Порядок столбцов, ожидаемый моделью.
        categorical_features: Столбцы, которые будут переданы CatBoost как категории.

    Returns:
        Копию выбранных столбцов. Категории преобразуются в string, а их пропуски заполняются
        меткой ``"missing"``. Числовые признаки и их пропуски не изменяются.
    """
    matrix = features.loc[:, feature_names].copy()
    for column in categorical_features:
        matrix[column] = matrix[column].astype("string").fillna("missing")
    return matrix

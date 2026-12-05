from __future__ import annotations

import pandas as pd
from catboost import CatBoostRegressor

REGRESSION_PARAMETERS = {
    "depth": 6,
    "learning_rate": 0.05,
    "loss_function": "RMSE",
}


def catboost_regression_metadata(seed: int, iterations: int) -> dict:
    """Возвращает общую конфигурацию CatBoost для эксперимента и отчёта."""
    return {"seed": seed, "iterations": iterations, **REGRESSION_PARAMETERS}


def make_catboost_regressor(seed: int, iterations: int) -> CatBoostRegressor:
    """Создаёт CatBoostRegressor с общей конфигурацией эксперимента."""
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
    """Выбирает признаки и заменяет пропуски в категориях понятной меткой."""
    matrix = features.loc[:, feature_names].copy()
    for column in categorical_features:
        matrix[column] = matrix[column].astype("string").fillna("missing")
    return matrix

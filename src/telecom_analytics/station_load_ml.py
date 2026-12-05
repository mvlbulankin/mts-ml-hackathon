"""Walk-forward прогноз прокси нагрузки на полной сетке станция-час.

Таргет - число начатых сессий, включая нулевые часы. Для каждого часа признаки используют только
фактические прошлые наблюдения той же станции. Модель обучается один раз на train и не переобучается
каждый час; walk-forward здесь описывает доступность данных для lag/rolling-признаков.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from telecom_analytics.baselines import _station_hour_grid
from telecom_analytics.data import SPLIT_BOUNDARIES
from telecom_analytics.metrics import regression_metrics
from telecom_analytics.ml_common import (
    catboost_regression_metadata,
    categorical_matrix,
    make_catboost_regressor,
)

LOAD_FEATURES = [
    "station_id",
    "hour",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_24",
    "lag_168",
    "rolling_mean_24",
    "rolling_std_24",
    "rolling_mean_168",
    "rolling_std_168",
]
CATEGORICAL_FEATURES = ["station_id"]
PREDICTION_COLUMNS = {
    "zero": None,
    "previous_day": "previous_day_prediction",
    "seasonal_week": "predicted_session_count",
    "catboost": "catboost_prediction_session_count",
}


def _build_load_features(station_hours: pd.DataFrame) -> pd.DataFrame:
    """Строит walk-forward признаки только по фактическим прошлым часам станции.

    Лаги 1/24/168 вычисляются после группировки по ``station_id``. Для rolling mean/std за 24/168
    часов сначала выполняется ``shift(1)``, поэтому текущий ``session_count`` не попадает в своё
    окно. ``min_periods=1`` разрешает короткую историю; std первого наблюдения остаётся NaN.
    Календарные признаки относятся к прогнозируемому часу и заранее известны.
    """
    features = station_hours.loc[
        :, ["station_id", "hour_start", "session_count", "split"]
    ].copy()
    features["hour"] = features["hour_start"].dt.hour.astype("int8")
    features["day_of_week"] = features["hour_start"].dt.day_of_week.astype("int8")
    features["is_weekend"] = (features["day_of_week"] >= 5).astype("int8")
    by_station = features.groupby("station_id", sort=False, observed=True)
    for lag in [1, 24, 168]:
        features[f"lag_{lag}"] = by_station["session_count"].shift(lag)
    history = by_station["session_count"].shift(1)
    history_by_station = history.groupby(features["station_id"], sort=False, observed=True)
    for window in [24, 168]:
        features[f"rolling_mean_{window}"] = history_by_station.transform(
            lambda values, window=window: values.rolling(window, min_periods=1).mean()
        )
        features[f"rolling_std_{window}"] = history_by_station.transform(
            lambda values, window=window: values.rolling(window, min_periods=1).std()
        )
    return features


def _model_features(features: pd.DataFrame) -> pd.DataFrame:
    return categorical_matrix(features, LOAD_FEATURES, CATEGORICAL_FEATURES)


def _prediction_metrics(predictions: pd.DataFrame) -> dict[str, dict]:
    actual = predictions["session_count"]
    return {
        method: regression_metrics(
            actual,
            actual * 0 if column is None else predictions[column],
            include_wape=True,
        )
        for method, column in PREDICTION_COLUMNS.items()
    }


def station_load_ml_experiment(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    seed: int = 42,
    iterations: int = 100,
    validation_start: str | pd.Timestamp | None = None,
    validation_end: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Сравнивает CatBoost с нулевым, дневным и недельным прогнозами на validation-сетке.

    Полная сетка строится от начала train до ``validation_end`` без downsampling. Входные строки
    validation используются как факты только после наступления соответствующего часа. Дневной и
    недельный бейзлайны берутся из тех же lag-признаков, поэтому все четыре метода оцениваются на
    одинаковых строках и по одинаковым MAE/RMSE/WAPE.

    Популярность станции определяется суммой train-сессий и делится на low/medium/high по терцилям.
    Отдельно вычисляются метрики активных и нулевых часов, чтобы средняя ошибка на разреженной сетке
    не скрывала качество в часах со спросом.

    Args:
        sessions: Сессии с ``station_id/start_time``.
        stations: Полный справочник станций; каждая станция включается в сетку.
        seed: Random seed CatBoost.
        iterations: Число деревьев; по умолчанию 100.
        validation_start: Начало оцениваемого месяца; по умолчанию 1 октября.
        validation_end: Конец оцениваемого месяца, не включается; по умолчанию 1 ноября.

    Returns:
        Пару ``(predictions, report)``. Predictions содержит каждую validation-ячейку, факт,
        дневной/недельный/CatBoost-прогнозы и диагностические группы. Отдельного столбца для
        нулевого метода нет: нулевой вектор создаётся непосредственно при расчёте метрик. Report
        фиксирует
        признаки, конфигурацию, размеры сетки, общие метрики и срезы по активности/популярности.
        Прокси нагрузки не равен телеметрии сети.
    """
    validation_start = pd.Timestamp(
        SPLIT_BOUNDARIES["validation_start"] if validation_start is None else validation_start
    )
    validation_end = pd.Timestamp(
        SPLIT_BOUNDARIES["test_start"] if validation_end is None else validation_end
    )
    station_hours = _station_hour_grid(
        sessions,
        stations,
        end=validation_end,
        validation_start=validation_start,
        test_start=validation_end,
    )
    features = _build_load_features(station_hours)
    train = features.loc[features["split"] == "train"].copy()
    predictions = features.loc[features["split"] == "validation"].copy()
    del station_hours, features
    for column in set(LOAD_FEATURES) - set(CATEGORICAL_FEATURES):
        train[column] = pd.to_numeric(train[column], errors="coerce").astype("float32")
        predictions[column] = pd.to_numeric(predictions[column], errors="coerce").astype(
            "float32"
        )
    predictions["predicted_session_count"] = predictions["lag_168"].astype("int32")
    predictions["previous_day_prediction"] = predictions["lag_24"].astype("int32")
    if train.empty:
        raise ValueError("Station load ML experiment requires non-empty train data")
    model = make_catboost_regressor(seed, iterations)
    model.fit(
        _model_features(train),
        train["session_count"],
        cat_features=CATEGORICAL_FEATURES,
    )
    predictions["catboost_prediction_session_count"] = model.predict(
        _model_features(predictions)
    ).clip(min=0)
    metrics = _prediction_metrics(predictions)
    train_popularity = train.groupby("station_id", observed=True)["session_count"].sum()
    low_upper = float(train_popularity.quantile(1 / 3))
    medium_upper = float(train_popularity.quantile(2 / 3))
    validation_popularity = predictions["station_id"].map(train_popularity)
    predictions["station_popularity_group"] = np.select(
        [validation_popularity <= low_upper, validation_popularity <= medium_upper],
        ["low", "medium"],
        default="high",
    )
    popularity_metrics = {
        group: _prediction_metrics(
            predictions.loc[predictions["station_popularity_group"] == group]
        )
        for group in ["low", "medium", "high"]
    }
    activity_metrics = {
        "active_hours": _prediction_metrics(
            predictions.loc[predictions["session_count"] > 0]
        ),
        "zero_hours": _prediction_metrics(
            predictions.loc[predictions["session_count"] == 0]
        ),
    }
    report = {
        "method": "past-only station-hour features and CatBoost RMSE",
        "validation_start": validation_start.isoformat(),
        "validation_end": validation_end.isoformat(),
        "validation_grid_rows": len(predictions),
        **catboost_regression_metadata(seed, iterations),
        "feature_names": LOAD_FEATURES.copy(),
        "categorical_features": CATEGORICAL_FEATURES.copy(),
        "train_rows": len(train),
        "metrics": {"validation": metrics},
        "errors_by_activity": activity_metrics,
        "errors_by_station_popularity": popularity_metrics,
        "station_popularity_thresholds": {
            "low_upper_train_sessions": low_upper,
            "medium_upper_train_sessions": medium_upper,
        },
    }
    return predictions.reset_index(drop=True), report

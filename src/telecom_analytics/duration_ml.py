"""Past-only прогноз длительности сессии с помощью CatBoost.

Момент прогноза - начало сессии. Текущие ``end_time`` и ``duration_seconds`` являются таргетом или
его производной и не входят в признаки; ``user_id`` нужен только для построения истории и срезов,
но сам моделью не используется. Пересекающиеся сессии входят в историю только после завершения.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from telecom_analytics.baselines import completed_duration_train, duration_baseline
from telecom_analytics.metrics import regression_metrics
from telecom_analytics.ml_common import (
    catboost_regression_metadata,
    categorical_matrix,
    make_catboost_regressor,
)

DURATION_FEATURES = [
    "station_id",
    "start_hour",
    "start_dayofweek",
    "start_is_weekend",
    "user_session_number",
    "previous_duration_seconds",
    "expanding_median_duration_seconds",
    "gap_seconds",
    "previous_station_id",
]
CATEGORICAL_FEATURES = ["station_id", "previous_station_id"]


def _build_duration_features(sessions: pd.DataFrame) -> pd.DataFrame:
    """Строит признаки начала сессии только по завершённой истории того же пользователя.

    Основной порядок строк - ``user_id/start_time/session_id``. Отдельная история отсортирована по
    ``end_time``: бинарный поиск выбирает последнюю сессию, завершённую не позднее начала текущей.
    Поэтому предыдущая по началу, но ещё не завершённая сессия не попадает в признаки.

    Expanding median вычисляется по завершённой истории с отдельной коррекцией текущей нулевой
    сессии: её собственная длительность не должна оказаться в медиане. Для пересекающихся сессий
    текущее значение также удаляется из префикса, если оно уже вошло по ``end_time``. Отсутствие
    истории остаётся NaN/NA и передаётся CatBoost как есть.
    """
    columns = [
        "session_id",
        "user_id",
        "station_id",
        "split",
        "duration_seconds",
        "start_time",
        "end_time",
    ]
    ordered = sessions.loc[:, columns].copy()
    ordered = ordered.sort_values(
        ["user_id", "start_time", "session_id"], kind="stable", na_position="last"
    ).reset_index(drop=True)
    ordered["start_hour"] = ordered["start_time"].dt.hour
    ordered["start_dayofweek"] = ordered["start_time"].dt.day_of_week
    ordered["start_is_weekend"] = (ordered["start_dayofweek"] >= 5).astype("int8")

    for column in [
        "user_session_number",
        "previous_duration_seconds",
        "expanding_median_duration_seconds",
    ]:
        ordered[column] = np.nan
    ordered["previous_station_id"] = pd.Series(
        pd.NA, index=ordered.index, dtype="Int32"
    )
    ordered["previous_end_time"] = pd.Series(
        pd.NaT, index=ordered.index, dtype="datetime64[ns]"
    )
    has_user = ordered["user_id"].notna()
    by_user = ordered.loc[has_user].groupby("user_id", sort=False, observed=True)
    ordered.loc[has_user, "user_session_number"] = by_user.cumcount() + 1
    history = ordered.loc[has_user & ordered["end_time"].notna()].sort_values(
        ["user_id", "end_time", "session_id"], kind="stable"
    )
    history["completed_median_duration_seconds"] = history.groupby(
        "user_id", sort=False, observed=True
    )["duration_seconds"].transform(lambda values: values.expanding().median())
    history_by_user = history.groupby("user_id", sort=False, observed=True).groups
    for user_id, user_rows in by_user.groups.items():
        history_rows = history_by_user.get(user_id)
        if history_rows is None:
            continue
        history_end_values = history.loc[history_rows, "end_time"].to_numpy()
        start_values = ordered.loc[user_rows, "start_time"].to_numpy()
        selected_positions = np.searchsorted(
            history_end_values, start_values, side="right"
        ) - 1
        self_positions = history_rows.get_indexer(user_rows)
        selected_current = (selected_positions >= 0) & (
            selected_positions == self_positions
        )
        # Нулевая текущая сессия не должна входить в собственную историю.
        history_positions = selected_positions.copy()
        history_positions[selected_current] -= 1
        has_history = (history_positions >= 0) & pd.notna(start_values)
        if not has_history.any():
            continue
        target_rows = user_rows[has_history]
        source_rows = history_rows[history_positions[has_history]]
        ordered.loc[target_rows, "previous_duration_seconds"] = history.loc[
            source_rows, "duration_seconds"
        ].to_numpy()
        ordered.loc[target_rows, "expanding_median_duration_seconds"] = history.loc[
            source_rows, "completed_median_duration_seconds"
        ].to_numpy()
        ordered.loc[target_rows, "previous_station_id"] = history.loc[
            source_rows, "station_id"
        ].to_numpy()
        ordered.loc[target_rows, "previous_end_time"] = history.loc[
            source_rows, "end_time"
        ].to_numpy()

        current_in_median = (
            has_history & (self_positions >= 0) & (selected_positions > self_positions)
        )
        affected_offsets = np.flatnonzero(current_in_median)
        for history_position in np.unique(history_positions[affected_offsets]):
            offsets = affected_offsets[
                history_positions[affected_offsets] == history_position
            ]
            current_rows = user_rows[offsets]
            eligible_rows = history_rows[: history_position + 1]
            durations = history.loc[eligible_rows, "duration_seconds"].dropna()
            sorted_durations = np.sort(
                durations.to_numpy(dtype=float, na_value=np.nan)
            )
            current_durations = history.loc[current_rows, "duration_seconds"].to_numpy(
                dtype=float, na_value=np.nan
            )
            has_current_duration = ~np.isnan(current_durations)
            removal_ranks = np.searchsorted(
                sorted_durations, current_durations, side="left"
            )
            remaining_counts = len(sorted_durations) - has_current_duration
            lower_indices = (remaining_counts - 1) // 2
            upper_indices = remaining_counts // 2
            lower_indices += has_current_duration & (lower_indices >= removal_ranks)
            upper_indices += has_current_duration & (upper_indices >= removal_ranks)
            medians = np.full(len(offsets), np.nan)
            nonempty = remaining_counts > 0
            # Удаляем текущее значение по рангу, не перестраивая префикс для каждой строки.
            medians[nonempty] = (
                sorted_durations[lower_indices[nonempty]]
                + sorted_durations[upper_indices[nonempty]]
            ) / 2
            ordered.loc[current_rows, "expanding_median_duration_seconds"] = medians

    ordered["previous_station_id"] = ordered["previous_station_id"].astype("Int32")
    ordered["gap_seconds"] = (
        ordered["start_time"] - ordered["previous_end_time"]
    ).dt.total_seconds()
    return ordered


def _model_features(features: pd.DataFrame) -> pd.DataFrame:
    return categorical_matrix(features, DURATION_FEATURES, CATEGORICAL_FEATURES)


def duration_ml_experiment(
    sessions: pd.DataFrame,
    *,
    seed: int = 42,
    iterations: int = 100,
    train_end: str | pd.Timestamp | None = None,
    include_user_id: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Обучает CatBoost длительности и сравнивает его с двумя медианными бейзлайнами.

    Используются только train/validation; November test отбрасывается до построения признаков.
    Модель обучается один раз на неотрицательных train-длительностях, завершённых к ``train_end``.
    Если граница не передана, она определяется по первому началу validation. Признаки validation
    могут использовать фактические более ранние сессии validation, если они уже завершились к
    моменту прогноза; это последовательный online-сценарий, а не доступ к будущему.

    Глобальная и иерархическая медианы пересчитываются на том же входе, после чего методы
    объединяются по ``session_id``. Прогноз CatBoost ограничивается нулём снизу. Группы активности
    пользователя строятся по терцилям числа завершённых к cutoff train-сессий; пользователь без
    такой истории - ``cold``.

    Args:
        sessions: Сессии с пользователем, станцией, split и временными полями.
        seed: Random seed CatBoost.
        iterations: Число деревьев; по умолчанию 100.
        train_end: Момент, к которому обучающая длительность должна быть известна.
        include_user_id: Включить `user_id` в predictions для кластерного анализа.
            По умолчанию False.

    Returns:
        Пару ``(predictions, report)``. Predictions содержит признаки, фактическую длительность,
        группу активности и прогнозы всех трёх методов. `user_id` включается только по запросу.
        Report фиксирует конфигурацию, число train строк, общие MAE/RMSE и отдельные метрики
        cold/low/medium/high.
    """
    scoped = sessions.loc[sessions["split"].isin(["train", "validation"])].copy()
    features = _build_duration_features(scoped)
    train = completed_duration_train(features, train_end=train_end)
    evaluation = features.loc[
        (features["split"] == "validation") & (features["duration_seconds"] >= 0)
    ].copy()
    if train.empty:
        raise ValueError("Duration ML experiment requires non-empty train data")

    model = make_catboost_regressor(seed, iterations)
    model.fit(
        _model_features(train),
        train["duration_seconds"],
        cat_features=CATEGORICAL_FEATURES,
    )
    evaluation["catboost_prediction_seconds"] = model.predict(
        _model_features(evaluation)
    ).clip(min=0)
    train_activity = (
        train.loc[train["user_id"].notna()].groupby("user_id", observed=True).size()
    )
    low_upper = float(train_activity.quantile(1 / 3))
    medium_upper = float(train_activity.quantile(2 / 3))
    validation_activity = evaluation["user_id"].astype("string").map(train_activity)
    evaluation["user_activity_group"] = np.select(
        [
            validation_activity.isna(),
            validation_activity <= low_upper,
            validation_activity <= medium_upper,
        ],
        ["cold", "low", "medium"],
        default="high",
    )

    baseline_predictions, baseline_report = duration_baseline(scoped, train_end=train_end)
    baseline_predictions = baseline_predictions.rename(
        columns={"predicted_duration_seconds": "hierarchical_prediction_seconds"}
    )
    predictions = evaluation.merge(
        baseline_predictions.drop(columns=["split", "duration_seconds"]),
        on="session_id",
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    predictions["global_median_prediction_seconds"] = baseline_report[
        "global_train_median_seconds"
    ]
    predictions = predictions.sort_values("session_id", kind="stable").reset_index(drop=True)

    prediction_columns = {
        "global_median": "global_median_prediction_seconds",
        "hierarchical": "hierarchical_prediction_seconds",
        "catboost": "catboost_prediction_seconds",
    }
    metrics = {
        method: regression_metrics(predictions["duration_seconds"], predictions[column])
        for method, column in prediction_columns.items()
    }
    activity_metrics = {}
    for group in ["cold", "low", "medium", "high"]:
        group_rows = predictions.loc[predictions["user_activity_group"] == group]
        activity_metrics[group] = {
            method: regression_metrics(group_rows["duration_seconds"], group_rows[column])
            for method, column in prediction_columns.items()
        }
    output_columns = [
        "session_id",
        "split",
        "duration_seconds",
        "user_activity_group",
        *DURATION_FEATURES,
        *prediction_columns.values(),
        "baseline_level",
    ]
    if include_user_id:
        output_columns.insert(1, "user_id")
    report = {
        "method": "past-only user history features and CatBoost RMSE",
        "feature_names": DURATION_FEATURES.copy(),
        "categorical_features": CATEGORICAL_FEATURES.copy(),
        **catboost_regression_metadata(seed, iterations),
        "train_rows": len(train),
        "activity_group_thresholds": {
            "low_upper_train_sessions": low_upper,
            "medium_upper_train_sessions": medium_upper,
        },
        "metrics": {"validation": metrics},
        "errors_by_user_activity": activity_metrics,
    }
    return predictions.loc[:, output_columns], report

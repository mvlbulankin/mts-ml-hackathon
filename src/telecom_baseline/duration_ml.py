from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from telecom_baseline.baselines import duration_baseline
from telecom_baseline.metrics import regression_metrics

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
    """Строит признаки начала сессии только по предыдущей истории того же пользователя."""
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
    ordered.loc[has_user, "previous_duration_seconds"] = by_user[
        "duration_seconds"
    ].shift()
    ordered.loc[has_user, "expanding_median_duration_seconds"] = by_user[
        "duration_seconds"
    ].transform(lambda values: values.shift().expanding().median())
    ordered.loc[has_user, "previous_station_id"] = by_user["station_id"].shift()
    ordered.loc[has_user, "previous_end_time"] = by_user["end_time"].shift()
    ordered["previous_station_id"] = ordered["previous_station_id"].astype("Int32")
    ordered["gap_seconds"] = (
        ordered["start_time"] - ordered["previous_end_time"]
    ).dt.total_seconds()
    return ordered


def _model_features(features: pd.DataFrame) -> pd.DataFrame:
    matrix = features.loc[:, DURATION_FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        matrix[column] = matrix[column].astype("string").fillna("missing")
    return matrix


def duration_ml_experiment(
    sessions: pd.DataFrame, *, seed: int = 42, iterations: int = 100
) -> tuple[pd.DataFrame, dict]:
    """Сравнивает CatBoost и медианные бейзлайны на одних строках validation."""
    scoped = sessions.loc[sessions["split"].isin(["train", "validation"])].copy()
    features = _build_duration_features(scoped)
    train = features.loc[
        (features["split"] == "train") & (features["duration_seconds"] >= 0)
    ]
    evaluation = features.loc[
        (features["split"] == "validation") & (features["duration_seconds"] >= 0)
    ].copy()
    if train.empty:
        raise ValueError("Duration ML experiment requires non-empty train data")

    model = CatBoostRegressor(
        iterations=iterations,
        depth=6,
        learning_rate=0.05,
        loss_function="RMSE",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(
        _model_features(train),
        train["duration_seconds"],
        cat_features=CATEGORICAL_FEATURES,
    )
    evaluation["catboost_prediction_seconds"] = model.predict(
        _model_features(evaluation)
    ).clip(min=0)
    train_activity = (
        features.loc[(features["split"] == "train") & features["user_id"].notna()]
        .groupby("user_id", observed=True)
        .size()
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

    baseline_predictions, baseline_report = duration_baseline(scoped)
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
    report = {
        "method": "past-only user history features and CatBoost RMSE",
        "feature_names": DURATION_FEATURES.copy(),
        "categorical_features": CATEGORICAL_FEATURES.copy(),
        "seed": seed,
        "iterations": iterations,
        "train_rows": len(train),
        "activity_group_thresholds": {
            "low_upper_train_sessions": low_upper,
            "medium_upper_train_sessions": medium_upper,
        },
        "metrics": {"validation": metrics},
        "errors_by_user_activity": activity_metrics,
    }
    return predictions.loc[:, output_columns], report

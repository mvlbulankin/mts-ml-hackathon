import numpy as np
import pandas as pd
from test_duration_ml import make_duration_sessions

from telecom_analytics.baselines import load_baseline
from telecom_analytics.duration_ml import duration_ml_experiment
from telecom_analytics.station_load_ml import LOAD_FEATURES, station_load_ml_experiment

PREDICTION_METHODS = {"zero", "previous_day", "seasonal_week", "catboost"}


def make_load_sessions() -> pd.DataFrame:
    rows = [
        (1, 10, "2014-09-30 22:00:00", "train"),
        (2, 10, "2014-09-30 22:30:00", "train"),
        (3, 10, "2014-09-30 23:00:00", "train"),
        (4, 20, "2014-09-30 22:00:00", "train"),
        (5, 20, "2014-09-30 23:00:00", "train"),
        (6, 10, "2014-10-01 00:00:00", "validation"),
        (7, 10, "2014-10-01 01:00:00", "validation"),
        (8, 20, "2014-10-01 01:00:00", "validation"),
        (9, 20, "2014-09-30 23:30:00", "train"),
        (10, 20, "2014-09-30 22:30:00", "train"),
    ]
    sessions = pd.DataFrame(rows, columns=["session_id", "station_id", "start_time", "split"])
    sessions["start_time"] = pd.to_datetime(sessions["start_time"])
    sessions["station_id"] = sessions["station_id"].astype("Int32")
    sessions["split"] = sessions["split"].astype("category")
    return sessions


def make_stations() -> pd.DataFrame:
    return pd.DataFrame({"station_id": pd.Series([10, 20], dtype="int32")})


def test_full_validation_grid_retains_zero_activity_hours() -> None:
    predictions, report = station_load_ml_experiment(
        make_load_sessions(), make_stations(), iterations=2
    )

    assert len(predictions) == 2 * 31 * 24
    assert (predictions["session_count"] == 0).any()
    assert report["validation_grid_rows"] == len(predictions)
    assert report["train_rows"] == 2 * 122 * 24


def test_lag_features_are_isolated_between_stations() -> None:
    predictions, _ = station_load_ml_experiment(
        make_load_sessions(), make_stations(), iterations=2
    )

    midnight = predictions.loc[predictions["hour_start"] == pd.Timestamp("2014-10-01")]
    lag_by_station = midnight.set_index("station_id")["lag_1"].to_dict()

    assert lag_by_station == {10: 1, 20: 2}


def test_current_hour_is_excluded_from_every_history_feature() -> None:
    sessions = make_load_sessions()
    original, _ = station_load_ml_experiment(sessions, make_stations(), iterations=2)
    current_sessions = pd.DataFrame(
        {
            "session_id": range(100, 150),
            "station_id": pd.Series([10] * 50, dtype="Int32"),
            "start_time": pd.Timestamp("2014-10-01 00:00:00"),
            "split": pd.Series(["validation"] * 50, dtype="category"),
        }
    )
    sessions = pd.concat([sessions, current_sessions], ignore_index=True)
    changed, _ = station_load_ml_experiment(sessions, make_stations(), iterations=2)

    current_hour = pd.Timestamp("2014-10-01")
    original_row = original.loc[
        (original["station_id"] == 10) & (original["hour_start"] == current_hour)
    ].iloc[0]
    changed_row = changed.loc[
        (changed["station_id"] == 10) & (changed["hour_start"] == current_hour)
    ].iloc[0]
    history_features = [
        "lag_1",
        "lag_24",
        "lag_168",
        "rolling_mean_24",
        "rolling_std_24",
        "rolling_mean_168",
        "rolling_std_168",
    ]

    pd.testing.assert_series_equal(original_row[history_features], changed_row[history_features])
    assert original_row["catboost_prediction_session_count"] == changed_row[
        "catboost_prediction_session_count"
    ]
    assert original_row["lag_24"] == 0
    assert original_row["lag_168"] == 0
    assert original_row["rolling_mean_24"] == 3 / 24
    assert original_row["rolling_mean_168"] == 3 / 168
    assert np.isclose(
        original_row["rolling_std_24"], np.std([2, 1, *([0] * 22)], ddof=1)
    )
    assert np.isclose(
        original_row["rolling_std_168"], np.std([2, 1, *([0] * 166)], ddof=1)
    )
    changed_next_hour = changed.loc[
        (changed["station_id"] == 10)
        & (changed["hour_start"] == current_hour + pd.Timedelta(hours=1))
    ].iloc[0]
    assert changed_next_hour["lag_1"] == 51


def test_future_validation_sessions_do_not_change_earlier_predictions() -> None:
    sessions = make_load_sessions()
    original, _ = station_load_ml_experiment(sessions, make_stations(), iterations=2)
    future_sessions = pd.DataFrame(
        {
            "session_id": range(300, 350),
            "station_id": pd.Series([10] * 50, dtype="Int32"),
            "start_time": pd.Timestamp("2014-10-02 00:00:00"),
            "split": pd.Series(["validation"] * 50, dtype="category"),
        }
    )
    sessions = pd.concat([sessions, future_sessions], ignore_index=True)
    changed, _ = station_load_ml_experiment(sessions, make_stations(), iterations=2)

    earlier = (original["station_id"] == 10) & (
        original["hour_start"] == pd.Timestamp("2014-10-01")
    )
    changed_earlier = (changed["station_id"] == 10) & (
        changed["hour_start"] == pd.Timestamp("2014-10-01")
    )
    pd.testing.assert_frame_equal(
        original.loc[earlier].reset_index(drop=True),
        changed.loc[changed_earlier].reset_index(drop=True),
    )


def test_all_models_use_exact_baseline_validation_rows_and_exclude_test() -> None:
    sessions = make_load_sessions()
    november = sessions.loc[sessions["session_id"] == 8].copy()
    november["session_id"] = 200
    november["start_time"] = pd.Timestamp("2014-11-01 01:00:00")
    november["split"] = "test"
    sessions = pd.concat([sessions, november], ignore_index=True)

    predictions, report = station_load_ml_experiment(
        sessions, make_stations(), iterations=2
    )
    baseline, _ = load_baseline(sessions, make_stations())
    baseline = baseline.loc[baseline["split"] == "validation"]
    keys = ["station_id", "hour_start"]

    pd.testing.assert_frame_equal(
        predictions[keys].reset_index(drop=True), baseline[keys].reset_index(drop=True)
    )
    assert predictions["split"].unique().tolist() == ["validation"]
    assert set(report["metrics"]) == {"validation"}
    assert set(report["metrics"]["validation"]) == {
        "zero",
        "previous_day",
        "seasonal_week",
        "catboost",
    }
    for metrics in report["metrics"]["validation"].values():
        assert metrics["rows"] == len(predictions)
        assert metrics["wape"] is not None


def test_numeric_load_features_are_float32() -> None:
    predictions, _ = station_load_ml_experiment(
        make_load_sessions(), make_stations(), iterations=2
    )

    for column in set(LOAD_FEATURES) - {"station_id"}:
        assert predictions[column].dtype == "float32"


def test_catboost_config_is_shared_between_duration_and_load() -> None:
    _, duration_report = duration_ml_experiment(make_duration_sessions(), iterations=2)
    _, load_report = station_load_ml_experiment(
        make_load_sessions(), make_stations(), iterations=2
    )

    expected = {
        "seed": 42,
        "iterations": 2,
        "depth": 6,
        "learning_rate": 0.05,
        "loss_function": "RMSE",
    }
    for key, value in expected.items():
        assert duration_report[key] == value
        assert load_report[key] == value


def test_station_load_output_is_deterministic() -> None:
    first_predictions, first_report = station_load_ml_experiment(
        make_load_sessions(), make_stations(), iterations=2
    )
    second_predictions, second_report = station_load_ml_experiment(
        make_load_sessions(), make_stations(), iterations=2
    )

    pd.testing.assert_frame_equal(first_predictions, second_predictions)
    assert first_report == second_report


def test_active_and_zero_hours_have_complete_identical_model_slices() -> None:
    predictions, report = station_load_ml_experiment(
        make_load_sessions(), make_stations(), iterations=2
    )

    assert set(report["errors_by_activity"]) == {"active_hours", "zero_hours"}
    for activity_group, methods in report["errors_by_activity"].items():
        assert set(methods) == set(PREDICTION_METHODS)
        for metrics in methods.values():
            assert metrics["wape"] is not None or activity_group == "zero_hours"
    assert report["errors_by_activity"]["active_hours"]["catboost"]["rows"] > 0
    assert report["errors_by_activity"]["zero_hours"]["catboost"]["rows"] > 0
    assert sum(
        methods["catboost"]["rows"]
        for methods in report["errors_by_activity"].values()
    ) == len(predictions)


def test_station_popularity_slices_use_train_activity() -> None:
    predictions, report = station_load_ml_experiment(
        make_load_sessions(), make_stations(), iterations=2
    )

    popularity_by_station = predictions.groupby("station_id", observed=True)[
        "station_popularity_group"
    ].first()
    assert popularity_by_station.to_dict() == {10: "low", 20: "high"}
    assert set(report["errors_by_station_popularity"]) == {"low", "medium", "high"}
    assert sum(
        methods["catboost"]["rows"]
        for methods in report["errors_by_station_popularity"].values()
    ) == len(predictions)
    for methods in report["errors_by_station_popularity"].values():
        assert set(methods) == PREDICTION_METHODS

from statistics import median

import numpy as np
import pandas as pd

from telecom_analytics.duration_ml import duration_ml_experiment


def make_duration_sessions() -> pd.DataFrame:
    rows = [
        (1, "user-a", 10, "2014-06-01 08:00:00", 60.0, "train"),
        (2, "user-a", 11, "2014-06-01 09:00:00", 120.0, "train"),
        (3, "user-a", 10, "2014-06-02 08:00:00", 180.0, "train"),
        (4, "user-b", 20, "2014-06-01 08:00:00", 600.0, "train"),
        (5, "user-b", 20, "2014-06-01 10:00:00", 0.0, "train"),
        (6, "user-b", 21, "2014-06-03 08:00:00", 10_800.0, "train"),
        (7, "user-a", 11, "2014-10-01 08:00:00", 240.0, "validation"),
        (8, "user-a", 10, "2014-10-02 08:00:00", 300.0, "validation"),
        (9, "user-b", 20, "2014-10-01 09:00:00", 0.0, "validation"),
        (10, "cold-user", 30, "2014-10-01 10:00:00", 10_800.0, "validation"),
    ]
    sessions = pd.DataFrame(
        rows,
        columns=[
            "session_id",
            "user_id",
            "station_id",
            "start_time",
            "duration_seconds",
            "split",
        ],
    )
    sessions["start_time"] = pd.to_datetime(sessions["start_time"])
    sessions["end_time"] = sessions["start_time"] + pd.to_timedelta(
        sessions["duration_seconds"], unit="s"
    )
    sessions["station_id"] = sessions["station_id"].astype("Int32")
    sessions["split"] = sessions["split"].astype("category")
    return sessions


def test_first_validation_session_has_empty_user_history() -> None:
    predictions, report = duration_ml_experiment(make_duration_sessions(), iterations=5)

    first_session = predictions.loc[predictions["session_id"] == 10].iloc[0]

    assert first_session["user_session_number"] == 1
    assert np.isnan(first_session["previous_duration_seconds"])
    assert np.isnan(first_session["expanding_median_duration_seconds"])
    assert np.isnan(first_session["gap_seconds"])
    assert pd.isna(first_session["previous_station_id"])
    assert "user_id" not in report["feature_names"]


def test_ml_training_uses_only_durations_known_at_cutoff() -> None:
    sessions = make_duration_sessions()
    cutoff = pd.Timestamp("2014-10-01")
    unfinished = sessions.iloc[[0]].copy()
    unfinished["session_id"] = 20
    unfinished["start_time"] = cutoff - pd.Timedelta(seconds=10)
    unfinished["end_time"] = cutoff + pd.Timedelta(seconds=10)
    unfinished["duration_seconds"] = 20.0
    sessions = pd.concat([sessions, unfinished], ignore_index=True)

    predictions, report = duration_ml_experiment(sessions, iterations=2, train_end=cutoff)

    assert report["train_rows"] == 6
    assert predictions["global_median_prediction_seconds"].eq(150.0).all()


def test_activity_groups_use_only_train_sessions_completed_at_cutoff() -> None:
    sessions = make_duration_sessions()
    cutoff = pd.Timestamp("2014-10-01")
    original_predictions, original_report = duration_ml_experiment(
        sessions, iterations=2, train_end=cutoff
    )
    unfinished = sessions.iloc[[0]].copy()
    unfinished["session_id"] = 20
    unfinished["user_id"] = "cold-user"
    unfinished["start_time"] = cutoff - pd.Timedelta(seconds=10)
    unfinished["end_time"] = cutoff + pd.Timedelta(seconds=10)
    unfinished["duration_seconds"] = 20.0

    changed_predictions, changed_report = duration_ml_experiment(
        pd.concat([sessions, unfinished], ignore_index=True),
        iterations=2,
        train_end=cutoff,
    )

    assert changed_report["train_rows"] == original_report["train_rows"] == 6
    assert changed_report["activity_group_thresholds"] == original_report[
        "activity_group_thresholds"
    ]
    pd.testing.assert_frame_equal(
        original_predictions[["session_id", "user_activity_group"]],
        changed_predictions[["session_id", "user_activity_group"]],
    )


def test_history_features_are_isolated_between_users() -> None:
    predictions, _ = duration_ml_experiment(make_duration_sessions(), iterations=5)

    user_a = predictions.loc[predictions["session_id"] == 7].iloc[0]
    user_b = predictions.loc[predictions["session_id"] == 9].iloc[0]

    assert user_a["previous_duration_seconds"] == 180.0
    assert user_a["expanding_median_duration_seconds"] == 120.0
    assert user_a["previous_station_id"] == 10
    assert user_b["previous_duration_seconds"] == 10_800.0
    assert user_b["expanding_median_duration_seconds"] == 600.0
    assert user_b["previous_station_id"] == 21


def test_overlapping_sessions_use_only_completed_history_at_current_start() -> None:
    sessions = make_duration_sessions()
    current_row = sessions["session_id"] == 7
    sessions.loc[current_row, "duration_seconds"] = 0.0
    sessions.loc[current_row, "end_time"] = sessions.loc[current_row, "start_time"]
    completed = sessions.loc[current_row].copy()
    completed["session_id"] = 11
    completed["start_time"] = pd.Timestamp("2014-10-01 05:00:00")
    completed["duration_seconds"] = 10_800.0
    completed["end_time"] = pd.Timestamp("2014-10-01 08:00:00")
    completed["station_id"] = 12
    running = sessions.loc[current_row].copy()
    running["session_id"] = 12
    running["start_time"] = pd.Timestamp("2014-10-01 07:00:00")
    running["duration_seconds"] = 7_200.0
    running["end_time"] = pd.Timestamp("2014-10-01 09:00:00")
    running["station_id"] = 13
    sessions = pd.concat([sessions, completed, running], ignore_index=True)

    original, _ = duration_ml_experiment(sessions, iterations=5)

    original_row = original.loc[original["session_id"] == 7].iloc[0]
    assert original_row["user_session_number"] == 6
    assert original_row["previous_duration_seconds"] == 10_800.0
    assert original_row["expanding_median_duration_seconds"] == 150.0
    assert original_row["gap_seconds"] == 0.0
    assert original_row["previous_station_id"] == 12
    assert original["gap_seconds"].dropna().ge(0).all()

    running_row = sessions["session_id"] == 12
    sessions.loc[running_row, "duration_seconds"] = 14_400.0
    sessions.loc[running_row, "end_time"] = pd.Timestamp("2014-10-01 11:00:00")
    sessions.loc[running_row, "station_id"] = 99
    changed, _ = duration_ml_experiment(sessions, iterations=5)

    changed_row = changed.loc[changed["session_id"] == 7].iloc[0]
    feature_columns = [
        "previous_duration_seconds",
        "expanding_median_duration_seconds",
        "gap_seconds",
        "previous_station_id",
    ]
    pd.testing.assert_series_equal(
        original_row[feature_columns], changed_row[feature_columns]
    )
    assert original_row["catboost_prediction_seconds"] == changed_row[
        "catboost_prediction_seconds"
    ]


def test_tied_zero_duration_sessions_use_leave_one_out_medians() -> None:
    sessions = make_duration_sessions()
    train = sessions.loc[
        (sessions["user_id"] == "user-a") & (sessions["split"] == "train")
    ].copy()
    train["duration_seconds"] = [10.0, 20.0, 20.0]
    train["end_time"] = train["start_time"] + pd.to_timedelta(
        train["duration_seconds"], unit="s"
    )
    tied_start = pd.Timestamp("2014-10-01 08:00:00")
    tied_ids = [101, 102, 103]
    tied_sessions = pd.DataFrame(
        {
            "session_id": tied_ids,
            "user_id": "user-a",
            "station_id": pd.Series([11] * 3, dtype="Int32"),
            "split": pd.Series(["validation"] * 3, dtype="category"),
            "duration_seconds": 0.0,
            "start_time": tied_start,
            "end_time": tied_start,
        }
    )
    sessions = pd.concat([train, tied_sessions], ignore_index=True)
    expected_medians = {
        current_id: median(
            [10.0, 20.0, 20.0]
            + [0.0 for other_id in tied_ids if other_id != current_id]
        )
        for current_id in tied_ids
    }
    assert expected_medians == dict.fromkeys(tied_ids, 10.0)

    predictions, _ = duration_ml_experiment(sessions, iterations=5)

    actual_medians = predictions.set_index("session_id")[
        "expanding_median_duration_seconds"
    ].to_dict()
    assert actual_medians == expected_medians
    assert predictions["previous_duration_seconds"].eq(0.0).all()
    assert predictions["gap_seconds"].eq(0.0).all()


def test_future_session_changes_do_not_change_earlier_predictions() -> None:
    sessions = make_duration_sessions()
    original, _ = duration_ml_experiment(sessions, iterations=5)
    future_row = sessions["session_id"] == 8
    sessions.loc[future_row, "duration_seconds"] = 99_999.0
    sessions.loc[future_row, "end_time"] = pd.Timestamp("2014-10-20 00:00:00")
    sessions.loc[future_row, "station_id"] = 99

    changed, _ = duration_ml_experiment(sessions, iterations=5)

    feature_columns = [
        "previous_duration_seconds",
        "expanding_median_duration_seconds",
        "gap_seconds",
        "previous_station_id",
    ]
    original_row = original.loc[original["session_id"] == 7].iloc[0]
    changed_row = changed.loc[changed["session_id"] == 7].iloc[0]
    pd.testing.assert_series_equal(
        original_row[feature_columns], changed_row[feature_columns]
    )
    assert original_row["catboost_prediction_seconds"] == changed_row[
        "catboost_prediction_seconds"
    ]


def test_current_target_end_time_and_raw_user_id_are_not_model_features() -> None:
    sessions = make_duration_sessions()
    original, report = duration_ml_experiment(sessions, iterations=5)
    current_row = sessions["session_id"] == 7
    sessions.loc[current_row, "duration_seconds"] = 75_000.0
    sessions.loc[current_row, "end_time"] = pd.Timestamp("2014-10-05 00:00:00")

    changed, _ = duration_ml_experiment(sessions, iterations=5)

    assert {"user_id", "end_time", "duration_seconds", "start_time"}.isdisjoint(
        report["feature_names"]
    )
    original_prediction = original.loc[original["session_id"] == 7].iloc[0]
    changed_prediction = changed.loc[changed["session_id"] == 7].iloc[0]
    assert original_prediction["catboost_prediction_seconds"] == changed_prediction[
        "catboost_prediction_seconds"
    ]


def test_zero_and_long_durations_are_preserved() -> None:
    predictions, report = duration_ml_experiment(make_duration_sessions(), iterations=5)

    assert report["train_rows"] == 6
    assert report["metrics"]["validation"]["catboost"]["rows"] == 4
    assert predictions["duration_seconds"].tolist().count(0.0) == 1
    assert predictions["duration_seconds"].tolist().count(10_800.0) == 1


def test_models_are_compared_on_identical_validation_rows_only() -> None:
    sessions = make_duration_sessions()
    november = sessions.loc[sessions["session_id"] == 10].copy()
    november["session_id"] = 11
    november["start_time"] = pd.Timestamp("2014-11-01 10:00:00")
    november["end_time"] = pd.Timestamp("2014-11-01 13:00:00")
    november["split"] = "test"
    sessions = pd.concat([sessions, november], ignore_index=True)

    predictions, report = duration_ml_experiment(sessions, iterations=5)

    assert predictions["split"].unique().tolist() == ["validation"]
    assert set(report["metrics"]) == {"validation"}
    assert 11 not in predictions["session_id"].tolist()
    assert predictions["session_id"].is_unique
    for metrics in report["metrics"]["validation"].values():
        assert metrics["rows"] == len(predictions)


def test_experiment_output_is_deterministic() -> None:
    sessions = make_duration_sessions()

    first_predictions, first_report = duration_ml_experiment(sessions, iterations=5)
    second_predictions, second_report = duration_ml_experiment(sessions, iterations=5)

    pd.testing.assert_frame_equal(first_predictions, second_predictions)
    assert first_report == second_report


def test_validation_errors_are_reported_by_train_activity_group() -> None:
    predictions, report = duration_ml_experiment(make_duration_sessions(), iterations=5)

    assert predictions.loc[predictions["session_id"] == 10, "user_activity_group"].item() == "cold"
    assert set(report["errors_by_user_activity"]) == {"cold", "low", "medium", "high"}
    for method in ["global_median", "hierarchical", "catboost"]:
        rows = sum(
            report["errors_by_user_activity"][group][method]["rows"]
            for group in ["cold", "low", "medium", "high"]
        )
        assert rows == len(predictions)

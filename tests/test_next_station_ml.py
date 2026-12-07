import pandas as pd
import pytest

from telecom_baseline.baselines import next_station_baseline
from telecom_baseline.next_station_ml import (
    next_station_change_ml_experiment,
    next_station_two_stage_ml_experiment,
)


def make_next_station_sessions() -> pd.DataFrame:
    rows = [
        (1, "user-a", 10, "2014-06-01 08:00:00", "train"),
        (2, "user-a", 11, "2014-06-01 09:00:00", "train"),
        (3, "user-a", 10, "2014-06-01 10:00:00", "train"),
        (4, "user-a", 11, "2014-06-01 11:00:00", "train"),
        (5, "user-a", 11, "2014-06-01 12:00:00", "train"),
        (6, "user-b", 20, "2014-06-01 08:00:00", "train"),
        (7, "user-b", 21, "2014-06-01 09:00:00", "train"),
        (8, "user-b", 20, "2014-06-01 10:00:00", "train"),
        (9, "user-b", 20, "2014-06-01 11:00:00", "train"),
        (10, "user-a", 11, "2014-10-01 08:00:00", "validation"),
        (11, "user-a", 10, "2014-10-01 09:00:00", "validation"),
        (12, "user-a", 11, "2014-10-01 10:00:00", "validation"),
        (13, "user-b", 20, "2014-10-01 08:00:00", "validation"),
        (14, "user-b", 20, "2014-10-01 09:00:00", "validation"),
        (15, "user-b", 21, "2014-10-01 10:00:00", "validation"),
        (16, "cold-user", 30, "2014-10-01 08:00:00", "validation"),
        (17, "cold-user", 31, "2014-10-01 09:00:00", "validation"),
    ]
    sessions = pd.DataFrame(
        rows,
        columns=["session_id", "user_id", "station_id", "start_time", "split"],
    )
    sessions["start_time"] = pd.to_datetime(sessions["start_time"])
    sessions["end_time"] = sessions["start_time"] + pd.Timedelta(minutes=30)
    sessions["station_id"] = sessions["station_id"].astype("Int32")
    sessions["split"] = pd.Categorical(
        sessions["split"], categories=["train", "validation", "test"]
    )
    return sessions


def make_next_stations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": pd.Series([10, 11, 20, 21, 30, 31], dtype="int32"),
            "station_latitude": [31.0, 31.01, 31.1, 31.11, 32.0, 32.01],
            "station_longitude": [121.0, 121.01, 121.1, 121.11, 122.0, 122.01],
        }
    )


def test_real_change_ranker_uses_the_same_validation_rows_as_baselines() -> None:
    sessions = make_next_station_sessions()
    stations = make_next_stations()

    predictions, report = next_station_change_ml_experiment(
        sessions, stations, iterations=2, candidate_k=3, top_k=2
    )
    _, baseline_report = next_station_baseline(sessions, top_k=2)

    assert predictions["session_id"].tolist() == [10, 11, 13, 14, 16]
    assert predictions["split"].unique().tolist() == ["validation"]
    assert report["train_change_contexts"] == 5
    assert report["target"] == "next station for real station changes only"
    assert set(report["metrics"]["validation"]) == {
        "station_transition",
        "persistence",
        "catboost_change_ranker",
    }
    for method in report["metrics"]["validation"].values():
        assert method["rows"] == len(predictions)
    assert report["metrics"]["validation"]["station_transition"] == baseline_report[
        "metrics"
    ]["validation"]["station_transition"]
    assert report["metrics"]["validation"]["persistence"] == baseline_report["metrics"][
        "validation"
    ]["persistence"]
    for method in report["metrics_by_target"]["real_changes"].values():
        assert method["rows"] == predictions["is_real_change"].sum()


def test_future_validation_station_does_not_enter_candidates_or_training() -> None:
    sessions = make_next_station_sessions()
    stations = make_next_stations()
    original, original_report = next_station_change_ml_experiment(
        sessions, stations, iterations=2, candidate_k=3, top_k=2
    )
    future = pd.DataFrame(
        {
            "session_id": [18, 19],
            "user_id": ["future-user", "future-user"],
            "station_id": pd.Series([40, 99], dtype="Int32"),
            "start_time": pd.to_datetime(["2014-10-02 08:00", "2014-10-02 09:00"]),
            "split": pd.Series(["validation", "validation"], dtype=sessions["split"].dtype),
        }
    )
    future["end_time"] = future["start_time"] + pd.Timedelta(minutes=30)
    changed_sessions = pd.concat([sessions, future], ignore_index=True)
    changed_stations = pd.concat(
        [
            stations,
            pd.DataFrame(
                {
                    "station_id": pd.Series([40, 99], dtype="int32"),
                    "station_latitude": [33.0, 33.01],
                    "station_longitude": [123.0, 123.01],
                }
            ),
        ],
        ignore_index=True,
    )

    changed, changed_report = next_station_change_ml_experiment(
        changed_sessions, changed_stations, iterations=2, candidate_k=3, top_k=2
    )

    original_ids = original["session_id"]
    prediction_columns = [
        column
        for column in original.columns
        if column.startswith(("transition_station_", "catboost_station_"))
    ]
    assert 99 not in changed_report["global_candidates"]
    assert changed_report["train_change_contexts"] == original_report["train_change_contexts"]
    pd.testing.assert_frame_equal(
        original.reset_index(drop=True),
        changed.loc[changed["session_id"].isin(original_ids)].reset_index(drop=True),
    )
    original_changed_rows = changed.loc[changed["session_id"].isin(original_ids)]
    assert not original_changed_rows[prediction_columns].eq(99).any().any()


def test_user_history_features_are_past_only_and_isolated_between_users() -> None:
    predictions, report = next_station_change_ml_experiment(
        make_next_station_sessions(),
        make_next_stations(),
        iterations=2,
        candidate_k=3,
        top_k=2,
    )

    user_a = predictions.loc[predictions["session_id"] == 10].iloc[0]
    user_b = predictions.loc[predictions["session_id"] == 13].iloc[0]
    cold_user = predictions.loc[predictions["session_id"] == 16].iloc[0]

    assert user_a["user_session_number"] == 6
    assert user_a["previous_station_id"] == 11
    assert user_a["previous_previous_station_id"] == 11
    assert user_a["user_previous_changes"] == 3
    assert user_a["user_previous_transitions"] == 4
    assert user_a["user_previous_change_ratio"] == 3 / 4
    assert user_a["gap_seconds"] == 10_524_600.0
    assert user_b["user_session_number"] == 5
    assert user_b["previous_station_id"] == 20
    assert user_b["previous_previous_station_id"] == 20
    assert user_b["user_previous_changes"] == 2
    assert user_b["user_previous_transitions"] == 3
    assert user_b["user_previous_change_ratio"] == 2 / 3
    assert user_b["gap_seconds"] == 10_528_200.0
    assert cold_user["user_session_number"] == 1
    assert cold_user["user_previous_changes"] == 0
    assert cold_user["user_previous_transitions"] == 0
    assert pd.isna(cold_user["user_previous_change_ratio"])
    assert pd.isna(cold_user["previous_station_id"])
    assert pd.isna(cold_user["previous_previous_station_id"])
    assert pd.isna(cold_user["gap_seconds"])
    assert {"user_id", "next_station_id", "next_split", "end_time"}.isdisjoint(
        report["feature_names"]
    )


def test_candidate_popularity_distance_and_direction_are_visible_in_top_prediction() -> None:
    predictions, report = next_station_change_ml_experiment(
        make_next_station_sessions(),
        make_next_stations(),
        iterations=2,
        candidate_k=3,
        top_k=2,
    )

    cold_station = predictions.loc[predictions["session_id"] == 16].iloc[0]
    candidate = int(cold_station["catboost_station_1"])
    train_popularity = {10: 1, 11: 3, 20: 1}

    assert candidate in train_popularity
    assert cold_station["catboost_top_1_train_popularity"] == train_popularity[candidate]
    assert cold_station["catboost_top_1_transition_count"] == 0
    assert 100 < cold_station["catboost_top_1_distance_km"] < 200
    assert 200 < cold_station["catboost_top_1_direction_degrees"] < 250
    assert 0 <= cold_station["catboost_top_1_score"] <= 1
    assert {
        "candidate_train_popularity",
        "current_candidate_transition_count",
        "candidate_distance_km",
        "candidate_direction_degrees",
    }.issubset(report["feature_names"])


def test_cold_start_slices_and_candidate_fallback_are_complete() -> None:
    predictions, report = next_station_change_ml_experiment(
        make_next_station_sessions(),
        make_next_stations(),
        iterations=2,
        candidate_k=3,
        top_k=2,
    )

    assert predictions.loc[predictions["is_cold_user"], "session_id"].tolist() == [16]
    assert predictions.loc[predictions["is_cold_station"], "session_id"].tolist() == [16]
    assert set(report["metrics_by_cold_start"]) == {
        "cold_users",
        "warm_users",
        "cold_stations",
        "warm_stations",
    }
    for methods in report["metrics_by_cold_start"].values():
        assert set(methods) == {
            "station_transition",
            "persistence",
            "catboost_change_ranker",
        }
    for group in ["cold_users", "cold_stations"]:
        for metrics in report["metrics_by_cold_start"][group].values():
            assert metrics["rows"] == 1
    for group in ["warm_users", "warm_stations"]:
        for metrics in report["metrics_by_cold_start"][group].values():
            assert metrics["rows"] == 4

    cold_row = predictions.loc[predictions["session_id"] == 16].iloc[0]
    cold_candidates = cold_row[
        ["catboost_station_1", "catboost_station_2"]
    ].tolist()
    assert len(cold_candidates) == len(set(cold_candidates))
    assert set(cold_candidates).issubset(report["global_candidates"])
    for _, row in predictions.iterrows():
        for method in ["transition", "catboost"]:
            ranked = [row[f"{method}_station_{rank}"] for rank in [1, 2]]
            ranked = [station for station in ranked if station >= 0]
            assert len(ranked) == len(set(ranked))


def test_default_report_has_top5_mrr_and_excludes_november() -> None:
    sessions = make_next_station_sessions()
    original, original_report = next_station_change_ml_experiment(
        sessions, make_next_stations(), iterations=2
    )
    november = sessions.loc[sessions["session_id"].isin([16, 17])].copy()
    november["session_id"] = [18, 19]
    november["start_time"] += pd.Timedelta(days=31)
    november["end_time"] += pd.Timedelta(days=31)
    november["split"] = pd.Categorical(
        ["test", "test"], categories=sessions["split"].cat.categories
    )
    with_november = pd.concat([sessions, november], ignore_index=True)

    predictions, report = next_station_change_ml_experiment(
        with_november, make_next_stations(), iterations=2
    )
    repeated_predictions, repeated_report = next_station_change_ml_experiment(
        with_november, make_next_stations(), iterations=2
    )

    assert predictions["split"].unique().tolist() == ["validation"]
    assert set(report["metrics"]) == {"validation"}
    assert not predictions["session_id"].isin([18, 19]).any()
    assert {
        "rows",
        "top_1_accuracy",
        "top_5_accuracy",
        "mrr",
    } == set(report["metrics"]["validation"]["catboost_change_ranker"])
    pd.testing.assert_frame_equal(original, predictions)
    assert original_report == report
    pd.testing.assert_frame_equal(predictions, repeated_predictions)
    assert report == repeated_report


def test_two_stage_gate_builds_a_coherent_ranked_list_on_the_same_rows() -> None:
    sessions = make_next_station_sessions()
    stations = make_next_stations()

    predictions, report = next_station_two_stage_ml_experiment(
        sessions, stations, iterations=2, candidate_k=3, top_k=2
    )

    assert predictions["session_id"].tolist() == [10, 11, 13, 14, 16]
    assert predictions["change_probability"].between(0, 1).all()
    assert predictions["predicted_change"].equals(
        predictions["change_probability"].ge(report["gate"]["threshold"])
    )
    _, baseline_report = next_station_baseline(sessions, top_k=2)
    assert report["train_transition_contexts"] == 7
    assert report["train_change_contexts"] == 5
    assert report["candidate_coverage"]["overall"] == pytest.approx(0.8)
    assert report["candidate_coverage"]["real_changes"] == pytest.approx(0.75)
    assert set(report["metrics"]["validation"]) == {
        "station_transition",
        "persistence",
        "catboost_change_ranker",
        "catboost_two_stage",
    }
    for method in report["metrics"]["validation"].values():
        assert method["rows"] == len(predictions)
    assert report["metrics"]["validation"]["station_transition"] == baseline_report[
        "metrics"
    ]["validation"]["station_transition"]
    assert report["metrics"]["validation"]["persistence"] == baseline_report["metrics"][
        "validation"
    ]["persistence"]
    for method in report["metrics_by_target"]["real_changes"].values():
        assert method["rows"] == predictions["is_real_change"].sum()
    for _, row in predictions.iterrows():
        current = row["current_station_id"]
        ranked = [row[f"two_stage_station_{rank}"] for rank in [1, 2]]
        ranked = [station for station in ranked if station >= 0]
        assert len(ranked) == len(set(ranked))
        if row["predicted_change"]:
            assert current not in ranked
        else:
            assert ranked[0] == current
            assert current not in ranked[1:]


def test_threshold_diagnostics_describe_gate_tradeoffs_without_new_models() -> None:
    _, report = next_station_two_stage_ml_experiment(
        make_next_station_sessions(),
        make_next_stations(),
        iterations=2,
        candidate_k=3,
        top_k=2,
    )

    diagnostics = report["threshold_diagnostics"]
    midpoint = next(row for row in diagnostics if row["threshold"] == 0.5)
    assert midpoint["overall"] == report["metrics"]["validation"]["catboost_two_stage"]
    assert midpoint["real_changes"] == report["metrics_by_target"]["real_changes"][
        "catboost_two_stage"
    ]
    assert diagnostics[0]["predicted_change_rate"] == 1.0
    assert diagnostics[-1]["predicted_change_rate"] == 0.0
    assert diagnostics[-1]["overall"]["top_1_accuracy"] == pytest.approx(
        1 - report["gate"]["actual_change_rate"]
    )


def test_two_stage_experiment_ignores_november() -> None:
    sessions = make_next_station_sessions()
    original, original_report = next_station_two_stage_ml_experiment(
        sessions, make_next_stations(), iterations=2, candidate_k=3, top_k=2
    )
    november = sessions.loc[sessions["session_id"].isin([16, 17])].copy()
    november["session_id"] = [18, 19]
    november["start_time"] += pd.Timedelta(days=31)
    november["end_time"] += pd.Timedelta(days=31)
    november["split"] = pd.Categorical(
        ["test", "test"], categories=sessions["split"].cat.categories
    )

    predictions, report = next_station_two_stage_ml_experiment(
        pd.concat([sessions, november], ignore_index=True),
        make_next_stations(),
        iterations=2,
        candidate_k=3,
        top_k=2,
    )

    pd.testing.assert_frame_equal(original, predictions)
    assert original_report == report
    assert report["november_test_used"] is False
    assert not predictions["session_id"].isin([18, 19]).any()


def test_two_stage_future_validation_station_does_not_enter_candidates_or_training() -> None:
    sessions = make_next_station_sessions()
    stations = make_next_stations()
    original, original_report = next_station_two_stage_ml_experiment(
        sessions, stations, iterations=2, candidate_k=3, top_k=2
    )
    future = pd.DataFrame(
        {
            "session_id": [18, 19],
            "user_id": ["future-user", "future-user"],
            "station_id": pd.Series([40, 99], dtype="Int32"),
            "start_time": pd.to_datetime(["2014-10-02 08:00", "2014-10-02 09:00"]),
            "split": pd.Series(["validation", "validation"], dtype=sessions["split"].dtype),
        }
    )
    future["end_time"] = future["start_time"] + pd.Timedelta(minutes=30)
    changed_sessions = pd.concat([sessions, future], ignore_index=True)
    changed_stations = pd.concat(
        [
            stations,
            pd.DataFrame(
                {
                    "station_id": pd.Series([40, 99], dtype="int32"),
                    "station_latitude": [33.0, 33.01],
                    "station_longitude": [123.0, 123.01],
                }
            ),
        ],
        ignore_index=True,
    )

    changed, changed_report = next_station_two_stage_ml_experiment(
        changed_sessions, changed_stations, iterations=2, candidate_k=3, top_k=2
    )

    original_ids = original["session_id"]
    prediction_columns = [
        column
        for column in original.columns
        if column.startswith(("transition_station_", "catboost_station_", "two_stage_station_"))
    ]
    assert 99 not in changed_report["global_candidates"]
    assert changed_report["train_change_contexts"] == original_report["train_change_contexts"]
    pd.testing.assert_frame_equal(
        original.reset_index(drop=True),
        changed.loc[changed["session_id"].isin(original_ids)].reset_index(drop=True),
    )
    original_changed_rows = changed.loc[changed["session_id"].isin(original_ids)]
    assert not original_changed_rows[prediction_columns].eq(99).any().any()


def test_two_stage_user_history_features_are_past_only_and_isolated() -> None:
    predictions, report = next_station_two_stage_ml_experiment(
        make_next_station_sessions(),
        make_next_stations(),
        iterations=2,
        candidate_k=3,
        top_k=2,
    )

    user_a = predictions.loc[predictions["session_id"] == 10].iloc[0]
    user_b = predictions.loc[predictions["session_id"] == 13].iloc[0]
    cold_user = predictions.loc[predictions["session_id"] == 16].iloc[0]

    assert user_a["user_session_number"] == 6
    assert user_a["previous_station_id"] == 11
    assert user_a["previous_previous_station_id"] == 11
    assert user_a["user_previous_changes"] == 3
    assert user_a["user_previous_transitions"] == 4
    assert user_a["user_previous_change_ratio"] == 3 / 4
    assert user_a["gap_seconds"] == 10_524_600.0
    assert user_b["user_session_number"] == 5
    assert user_b["previous_station_id"] == 20
    assert user_b["previous_previous_station_id"] == 20
    assert user_b["user_previous_changes"] == 2
    assert user_b["user_previous_transitions"] == 3
    assert user_b["user_previous_change_ratio"] == 2 / 3
    assert user_b["gap_seconds"] == 10_528_200.0
    assert cold_user["user_session_number"] == 1
    assert cold_user["user_previous_changes"] == 0
    assert cold_user["user_previous_transitions"] == 0
    assert pd.isna(cold_user["user_previous_change_ratio"])
    assert pd.isna(cold_user["previous_station_id"])
    assert pd.isna(cold_user["previous_previous_station_id"])
    assert pd.isna(cold_user["gap_seconds"])
    assert {"user_id", "next_station_id", "next_split", "end_time"}.isdisjoint(
        report["ranker_feature_names"]
    )


def test_two_stage_cold_start_slices_and_candidate_fallback_are_complete() -> None:
    predictions, report = next_station_two_stage_ml_experiment(
        make_next_station_sessions(),
        make_next_stations(),
        iterations=2,
        candidate_k=3,
        top_k=2,
    )

    assert predictions.loc[predictions["is_cold_user"], "session_id"].tolist() == [16]
    assert predictions.loc[predictions["is_cold_station"], "session_id"].tolist() == [16]
    assert set(report["metrics_by_cold_start"]) == {
        "cold_users",
        "warm_users",
        "cold_stations",
        "warm_stations",
    }
    for methods in report["metrics_by_cold_start"].values():
        assert set(methods) == {
            "station_transition",
            "persistence",
            "catboost_change_ranker",
            "catboost_two_stage",
        }
    for group in ["cold_users", "cold_stations"]:
        for metrics in report["metrics_by_cold_start"][group].values():
            assert metrics["rows"] == 1
    for group in ["warm_users", "warm_stations"]:
        for metrics in report["metrics_by_cold_start"][group].values():
            assert metrics["rows"] == 4

    cold_row = predictions.loc[predictions["session_id"] == 16].iloc[0]
    cold_candidates = cold_row[
        ["catboost_station_1", "catboost_station_2"]
    ].tolist()
    assert len(cold_candidates) == len(set(cold_candidates))
    assert set(cold_candidates).issubset(report["global_candidates"])
    for _, row in predictions.iterrows():
        for method in ["transition", "catboost"]:
            ranked = [row[f"{method}_station_{rank}"] for rank in [1, 2]]
            ranked = [station for station in ranked if station >= 0]
            assert len(ranked) == len(set(ranked))

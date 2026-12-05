import pandas as pd

from telecom_analytics.movement_review import movement_anomaly_review

APPROXIMATE_LATITUDE_DEGREE_KM = 1.111949


def make_movement_review_sessions() -> pd.DataFrame:
    rows = []

    def add_transition(session_id: int, user_id: str, speed_kmh: float, gap_seconds: float) -> None:
        previous_start = pd.Timestamp("2014-10-01 00:00:00")
        previous_end = previous_start + pd.Timedelta(seconds=60)
        current_start = previous_end + pd.Timedelta(seconds=gap_seconds)
        rows.extend(
            [
                {
                    "session_id": session_id,
                    "user_id": user_id,
                    "station_id": 10,
                    "latitude": 31.0,
                    "longitude": 121.0,
                    "start_time": previous_start,
                    "end_time": previous_end,
                    "split": "validation",
                },
                {
                    "session_id": session_id + 1,
                    "user_id": user_id,
                    "station_id": 11,
                    "latitude": 31.01,
                    "longitude": 121.0,
                    "start_time": current_start,
                    "end_time": current_start + pd.Timedelta(seconds=60),
                    "split": "validation",
                },
            ]
        )

    for index in range(45):
        speed = 1001 + index * 10
        add_transition(
            1 + index * 2,
            f"user-{index:02d}",
            speed,
            APPROXIMATE_LATITUDE_DEGREE_KM / speed * 3600,
        )
    add_transition(
        100,
        "not-a-signal",
        900,
        APPROXIMATE_LATITUDE_DEGREE_KM / 900 * 3600,
    )
    add_transition(102, "zero-gap", 5000, 0)
    sessions = pd.DataFrame(rows)
    sessions["station_id"] = sessions["station_id"].astype("Int32")
    sessions["split"] = pd.Categorical(
        sessions["split"], categories=["train", "validation", "test"]
    )
    return sessions


def test_review_selects_40_unique_top_borderline_and_random_signals() -> None:
    review, report = movement_anomaly_review(make_movement_review_sessions(), seed=42)

    assert len(review) == 40
    assert review["session_id"].is_unique
    assert review["review_group"].value_counts().to_dict() == {
        "top": 16,
        "borderline": 14,
        "random": 10,
    }
    assert review["review_group"].tolist() == (
        ["top"] * 16 + ["borderline"] * 14 + ["random"] * 10
    )
    assert {
        "user_id",
        "previous_station_id",
        "station_id",
        "previous_end_time",
        "start_time",
        "gap_seconds",
        "distance_km",
        "speed_kmh",
        "review_group",
    }.issubset(review.columns)
    assert review["gap_seconds"].gt(0).all()
    assert review["distance_km"].gt(1).all()
    assert review["speed_kmh"].gt(1000).all()
    assert review.loc[review["review_group"] == "top", "speed_kmh"].is_monotonic_decreasing
    assert review.loc[
        review["review_group"] == "borderline", "speed_kmh"
    ].is_monotonic_increasing
    assert report["review_size"] == 40
    assert report["november_test_used"] is False


def test_alert_rate_excludes_non_positive_gaps_and_has_no_label_metrics() -> None:
    review, report = movement_anomaly_review(make_movement_review_sessions(), seed=42)

    metrics = report["metrics"]["validation"]
    assert metrics["transitions"] == 47
    assert metrics["evaluable_transitions"] == 46
    assert metrics["non_positive_gaps"] == 1
    assert metrics["anomalies"] == 45
    assert report["alert_rate"] == 45 / 46
    assert report["candidate_pool"] == 45
    assert not review["user_id"].eq("zero-gap").any()
    assert report["precision_recall_reported"] is False
    assert "precision" not in metrics
    assert "recall" not in metrics


def test_review_is_deterministic_and_excludes_november() -> None:
    sessions = make_movement_review_sessions()
    original, original_report = movement_anomaly_review(sessions, seed=42)
    repeated, repeated_report = movement_anomaly_review(sessions, seed=42)

    november = sessions.loc[sessions["user_id"] == "user-00"].copy()
    november["session_id"] = [200, 201]
    november["user_id"] = "november-user"
    november["start_time"] += pd.Timedelta(days=31)
    november["end_time"] += pd.Timedelta(days=31)
    november["split"] = pd.Categorical(
        ["test", "test"], categories=sessions["split"].cat.categories
    )
    with_november = pd.concat([sessions, november], ignore_index=True)
    changed, changed_report = movement_anomaly_review(with_november, seed=42)

    pd.testing.assert_frame_equal(original, repeated)
    assert original_report == repeated_report
    pd.testing.assert_frame_equal(original, changed)
    assert original_report == changed_report

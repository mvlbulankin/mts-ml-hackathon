import pandas as pd

from telecom_analytics.baselines import duration_baseline, predict_duration_from_medians


def test_duration_prediction_uses_hierarchical_fallbacks() -> None:
    evaluation = pd.DataFrame(
        {
            "session_id": [1, 2, 3, 4, 5],
            "station_id": pd.Series([1, 1, 2, None, 3], dtype="Int32"),
            "hour": [8, 9, 8, 8, 7],
            "duration_seconds": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    station_hour = pd.DataFrame(
        {"station_id": [1], "hour": [8], "station_hour_prediction": [100.0]}
    )
    station = pd.DataFrame({"station_id": [1], "station_prediction": [110.0]})
    hour = pd.DataFrame({"hour": [8], "hour_prediction": [120.0]})

    result = predict_duration_from_medians(evaluation, station_hour, station, hour, 130.0)

    assert result["predicted_duration_seconds"].tolist() == [
        100.0,
        110.0,
        120.0,
        120.0,
        130.0,
    ]
    assert result["baseline_level"].tolist() == [
        "station_hour",
        "station",
        "hour",
        "hour",
        "global",
    ]


def test_duration_baseline_uses_only_completed_train_durations_at_default_cutoff() -> None:
    sessions = pd.DataFrame(
        {
            "session_id": [1, 2, 3, 4, 5, 6],
            "station_id": pd.Series([10, 10, 20, 10, 30, 10], dtype="Int32"),
            "split": pd.Categorical(
                ["train", "train", "train", "train", "validation", "validation"]
            ),
            "duration_seconds": [60.0, 180.0, 7_200.0, 3_610.0, 30.0, 300.0],
            "start_time": pd.to_datetime(
                [
                    "2014-06-01 08:00",
                    "2014-06-02 08:00",
                    "2014-09-30 22:00",
                    "2014-09-30 23:00",
                    "2014-10-01 00:00",
                    "2014-10-02 23:00",
                ]
            ),
        }
    )
    sessions["end_time"] = sessions["start_time"] + pd.to_timedelta(
        sessions["duration_seconds"], unit="s"
    )

    predictions, report = duration_baseline(sessions)

    # Сессия 3 завершилась ровно на cutoff и доступна, а сессия 4 — ещё нет.
    assert report["global_train_median_seconds"] == 180.0
    prediction = predictions.loc[predictions["session_id"] == 6].iloc[0]
    assert prediction["predicted_duration_seconds"] == 120.0
    assert prediction["baseline_level"] == "station"

import pandas as pd

from telecom_baseline.duration_baseline import predict_duration_from_medians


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

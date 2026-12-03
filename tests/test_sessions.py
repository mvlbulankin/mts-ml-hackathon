import pandas as pd

from telecom_baseline.sessions import normalize_sessions

BOUNDARIES = {
    "train_start": "2014-06-01",
    "validation_start": "2014-10-01",
    "test_start": "2014-11-01",
    "test_end": "2014-12-01",
}


def test_normalize_sessions_builds_traceable_session_rows() -> None:
    raw = pd.DataFrame(
        {
            "month": [201406, 201406],
            "date": [1, 1],
            "start time": ["2014-06-01 10:00:00", "2014-06-01 11:00:00"],
            "end time": ["2014-06-01 10:01:30", "2014-06-01 10:59:00"],
            "latitude": [31.2, 31.3],
            "longitude": [121.5, 121.6],
            "user id": [" user-a ", "user-b"],
        }
    )

    result = normalize_sessions(
        raw,
        source_file="data_6.1~6.15.xlsx",
        session_id_start=100,
        split_boundaries=BOUNDARIES,
    )

    assert result["session_id"].tolist() == [100, 101]
    assert result["duration_seconds"].tolist() == [90.0, -60.0]
    assert result["user_id"].tolist() == ["user-a", "user-b"]
    assert result["source_row"].tolist() == [2, 3]
    assert result["split"].tolist() == ["train", "train"]

from pathlib import Path

import pandas as pd

from telecom_analytics.data import load_sessions, prepare_sessions


def test_tiny_excel_is_prepared_and_loaded_with_types(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame(
        {
            "month": [201406, 201406, 201410],
            "date": [1, 1, 1],
            "start time": pd.to_datetime(
                ["2014-06-01 10:00:00", "2014-06-01 11:00:00", "2014-10-01 09:00:00"]
            ),
            "end time": pd.to_datetime(
                ["2014-06-01 10:01:00", "2014-06-01 11:02:00", "2014-10-01 09:03:00"]
            ),
            "latitude": [31.2, 31.2, None],
            "longitude": [121.5, 121.5, None],
            "user id": ["user-a", "user-a", "user-b"],
        }
    ).to_excel(raw_dir / "data_6.1~6.15.xlsx", index=False)

    data_dir = tmp_path / "data"
    prepare_sessions(raw_dir, data_dir)
    sessions = load_sessions(data_dir)

    assert (data_dir / "sessions.csv").exists()
    assert (data_dir / "stations.csv").exists()
    assert sessions["session_id"].tolist() == [0, 1, 2]
    assert sessions["split"].tolist() == ["train", "train", "validation"]
    assert sessions["user_id"].nunique() == 2
    assert sessions["station_id"].nunique() == 1
    assert sessions["station_id"].isna().sum() == 1
    assert pd.api.types.is_datetime64_any_dtype(sessions["start_time"])

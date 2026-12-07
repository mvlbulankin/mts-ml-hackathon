import numpy as np
import pandas as pd
import pytest

from telecom_analytics.inactivity_neighbors import neighbor_activity_context

DECISION = pd.Timestamp("2014-10-01 10:00")


def make_neighbor_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    stations = pd.DataFrame(
        {
            "station_id": pd.Series([0, 1, 2, 3, 4, 100], dtype="int32"),
            "station_latitude": [31.0, 31.0, 31.0, 31.0, 31.0, 35.0],
            "station_longitude": [121.0, 121.005, 121.015, 121.03, 121.1, 130.0],
        }
    )
    rows = []

    def add_session(station_id: int, start_time: str, split: str = "train") -> None:
        rows.append((station_id, pd.Timestamp(start_time), split))

    for station_id in [0, 1, 2, 3, 4, 100]:
        add_session(station_id, "2014-06-01 00:00")
    # Пятнадцать активных часов из семнадцати однотипных; два часа остаются нулевыми.
    for start_time in pd.date_range("2014-06-04 09:00", "2014-09-10 09:00", freq="7D"):
        for station_id in [1, 2]:
            add_session(station_id, str(start_time))

    add_session(1, "2014-10-01 09:15", "validation")
    add_session(3, "2014-10-01 09:30", "validation")
    add_session(4, "2014-10-01 09:45", "validation")
    add_session(1, "2014-10-01 10:30", "validation")
    add_session(1, "2014-11-01 09:00", "test")

    sessions = pd.DataFrame(rows, columns=["station_id", "start_time", "split"])
    sessions.insert(0, "session_id", range(len(sessions)))
    sessions["station_id"] = sessions["station_id"].astype("Int32")
    sessions["split"] = pd.Categorical(
        sessions["split"], categories=["train", "validation", "test"]
    )
    return sessions, stations


def test_neighbor_context_normalizes_activity_and_includes_zero_train_hours() -> None:
    sessions, stations = make_neighbor_inputs()
    original = sessions.copy()
    result = neighbor_activity_context(
        sessions, stations, station_id=0, decision_time=DECISION
    )

    pd.testing.assert_frame_equal(sessions, original)
    by_radius = result.set_index("radius_km")
    assert by_radius["neighbors"].tolist() == [1, 2, 3]
    assert by_radius["active_neighbors"].tolist() == [1, 1, 2]
    assert by_radius["active_fraction"].tolist() == pytest.approx([1.0, 0.5, 2 / 3])
    assert by_radius["train_p10"].tolist() == pytest.approx([0.6, 0.6, 0.4])
    assert by_radius["train_median"].tolist() == pytest.approx([1.0, 1.0, 2 / 3])
    assert by_radius["context_available"].all()

    without_future = neighbor_activity_context(
        sessions.loc[sessions["start_time"].lt(DECISION)],
        stations,
        station_id=0,
        decision_time=DECISION,
    )
    pd.testing.assert_frame_equal(result, without_future)


def test_neighbor_context_reports_zero_coverage() -> None:
    sessions, stations = make_neighbor_inputs()

    result = neighbor_activity_context(
        sessions, stations, station_id=100, decision_time=DECISION
    )

    assert result["neighbors"].eq(0).all()
    assert result["active_neighbors"].eq(0).all()
    assert result["active_fraction"].isna().all()
    assert result["train_p10"].isna().all()
    assert result["train_median"].isna().all()
    assert not result["context_available"].any()
    assert result["active_fraction"].dtype == np.dtype("float64")


def test_neighbor_context_requires_whole_october_decision_hour() -> None:
    sessions, stations = make_neighbor_inputs()

    with pytest.raises(ValueError, match="whole hour"):
        neighbor_activity_context(
            sessions,
            stations,
            station_id=0,
            decision_time=DECISION + pd.Timedelta(minutes=30),
        )
    with pytest.raises(ValueError, match="October validation"):
        neighbor_activity_context(
            sessions,
            stations,
            station_id=0,
            decision_time=pd.Timestamp("2014-11-01 10:00"),
        )

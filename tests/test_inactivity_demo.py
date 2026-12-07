import pandas as pd
import pytest

from telecom_analytics.inactivity_demo import inactivity_scenario

START = pd.Timestamp("2014-10-01 09:00")
END = pd.Timestamp("2014-10-01 13:00")


def make_demo_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    times = pd.date_range("2014-06-01", "2014-10-01 16:00", freq="30min")
    # Одна завершённая трёхчасовая пауза в train для station-specific статистики.
    times = times[(times <= "2014-06-04 00:00") | (times >= "2014-06-04 03:00")]
    sessions = pd.DataFrame(
        {
            "session_id": range(len(times)),
            "station_id": pd.Series(1, index=range(len(times)), dtype="Int32"),
            "start_time": times,
        }
    )
    sessions["split"] = pd.Categorical(
        sessions["start_time"].dt.month.map(lambda month: "train" if month < 10 else "validation"),
        categories=["train", "validation", "test"],
    )
    stations = pd.DataFrame(
        {
            "station_id": pd.Series([1], dtype="int32"),
            "station_latitude": [31.2],
            "station_longitude": [121.5],
        }
    )
    return sessions, stations


def test_hidden_sessions_create_episode_with_control_and_recovery_boundary() -> None:
    sessions, stations = make_demo_inputs()
    original = sessions.copy()

    outputs, report = inactivity_scenario(sessions, stations, station_id=1, start=START, end=END)

    pd.testing.assert_frame_equal(sessions, original)
    assert report["removed_sessions"] == 8
    assert report["control"]["alert_hours"] == 0
    assert report["scenario"]["alert_hours"] == 3
    assert report["new_alert_hours"] == 3
    assert report["first_new_signal_hour"] == "2014-10-01T10:00:00"
    assert report["delay_minutes"] == 60.0
    assert report["november_test_used"] is False

    episodes = outputs["signal_episodes"]
    scenario_episode = episodes.loc[episodes["scenario"] == "hidden_sessions"].iloc[0]
    assert scenario_episode["episode_start_hour"] == START + pd.Timedelta(hours=1)
    assert scenario_episode["alert_hours"] == 4
    assert scenario_episode["next_session_start"] == END
    assert not scenario_episode["is_right_censored"]

    current = outputs["current_intervals"]
    control = current.loc[current["scenario"] == "control"].set_index("hour_start")
    changed = current.loc[current["scenario"] == "hidden_sessions"].set_index("hour_start")
    pd.testing.assert_series_equal(
        control["alert_threshold_seconds"], changed["alert_threshold_seconds"], check_names=False
    )


def test_future_sessions_cannot_change_earlier_scenario_decisions() -> None:
    sessions, stations = make_demo_inputs()
    full_outputs, full_report = inactivity_scenario(
        sessions, stations, station_id=1, start=START, end=END
    )
    cutoff = pd.Timestamp("2014-10-01 10:00")
    truncated_outputs, _ = inactivity_scenario(
        sessions.loc[sessions["start_time"].lt(cutoff)],
        stations,
        station_id=1,
        start=START,
        end=END,
    )

    full_current = full_outputs["current_intervals"]
    truncated_current = truncated_outputs["current_intervals"]
    pd.testing.assert_frame_equal(
        full_current.loc[full_current["hour_start"].le(cutoff)].reset_index(drop=True),
        truncated_current.loc[truncated_current["hour_start"].le(cutoff)].reset_index(drop=True),
    )

    november = sessions.iloc[[-1]].copy()
    november["session_id"] = len(sessions)
    november["start_time"] = pd.Timestamp("2014-11-01 00:00")
    november["split"] = pd.Categorical(
        ["test"], categories=sessions["split"].cat.categories
    )
    november_outputs, november_report = inactivity_scenario(
        pd.concat([sessions, november], ignore_index=True),
        stations,
        station_id=1,
        start=START,
        end=END,
    )
    pd.testing.assert_frame_equal(
        full_outputs["current_intervals"], november_outputs["current_intervals"]
    )
    pd.testing.assert_frame_equal(
        full_outputs["signal_episodes"], november_outputs["signal_episodes"]
    )
    assert full_report == november_report


def test_scenario_rejects_non_hour_and_november_windows() -> None:
    sessions, stations = make_demo_inputs()

    with pytest.raises(ValueError, match="whole hours"):
        inactivity_scenario(
            sessions,
            stations,
            station_id=1,
            start=START + pd.Timedelta(minutes=30),
            end=END,
        )
    with pytest.raises(ValueError, match="October validation"):
        inactivity_scenario(
            sessions,
            stations,
            station_id=1,
            start=pd.Timestamp("2014-11-01 09:00"),
            end=pd.Timestamp("2014-11-01 13:00"),
        )

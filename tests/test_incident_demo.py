import pandas as pd
import pytest

from telecom_baseline.incident_demo import (
    CONTROL,
    INCIDENT,
    compare_incident_windows,
    incident_demo,
)

START = pd.Timestamp("2014-10-01 09:00")
END = pd.Timestamp("2014-10-01 13:00")


@pytest.fixture
def sample():
    times = pd.date_range("2014-06-01", "2014-10-01 16:00", freq="30min")
    # Оставляем одну историческую паузу в три часа для условной медианы.
    times = times[(times <= "2014-06-04 00:00") | (times >= "2014-06-04 03:00")]
    sessions = pd.concat(
        [
            pd.DataFrame({"station_id": 1, "start_time": times}),
            pd.DataFrame({"station_id": 2, "start_time": times[::2]}),
        ],
        ignore_index=True,
    )
    stations = pd.DataFrame(
        {
            "station_id": [1, 2],
            "station_latitude": [31.2, 31.2],
            "station_longitude": [121.5, 121.501],
        }
    )
    return sessions, stations


def test_single_alert_and_recovery_at_end_boundary(sample):
    sessions, stations = sample
    original = sessions.copy()
    timeline, alerts, neighbors = incident_demo(sessions, stations, START, END)
    pd.testing.assert_frame_equal(sessions, original)
    assert list(neighbors) == [2]
    assert alerts.scenario.tolist() == [INCIDENT]
    signal = alerts.iloc[0]
    assert signal.decision_time == START + pd.Timedelta(hours=1)
    assert signal.delay_min == 60
    assert signal.elapsed_min == 90
    assert signal.remaining_min == 90
    assert signal.next_start == END
    assert signal.actual_min == 180
    assert "локальный" in signal.cause
    assert not timeline.loc[timeline.scenario == CONTROL, "alert"].any()


def test_later_sessions_cannot_change_an_earlier_decision(sample):
    sessions, stations = sample
    cutoff = pd.Timestamp("2014-10-01 10:00")
    full, _, _ = incident_demo(sessions, stations, START, cutoff)
    # В одной версии есть подключения ровно в 10:00 и в 10:30.
    truncated, alerts, _ = incident_demo(
        sessions.loc[sessions.start_time < cutoff], stations, START, cutoff
    )
    pd.testing.assert_frame_equal(
        full.loc[full.decision_time <= cutoff], truncated.loc[truncated.decision_time <= cutoff]
    )
    assert alerts.loc[alerts.scenario == INCIDENT, "next_start"].isna().all()


def test_window_comparison_counts_hidden_events_and_keeps_control(sample):
    sessions, stations = sample
    before_october = sessions.start_time.lt("2014-10-01")
    sessions["split"] = before_october.map({True: "train", False: "validation"})
    windows = compare_incident_windows(sessions, stations, [START], ranks=(1, 100))
    assert windows[["rank", "station_id", "removed", "control", "alerts"]].values.tolist() == [
        [1, 1, 8, 0, 1]
    ]
    assert windows.delay_min.iloc[0] == 60


def test_nearby_drop_changes_explanation_and_empty_history_has_no_eta(sample):
    sessions, stations = sample
    keep = ~((sessions.station_id == 2) & (sessions.start_time >= START))
    fill = pd.DataFrame(
        {
            "station_id": 1,
            "start_time": pd.date_range("2014-06-04 00:30", periods=5, freq="30min"),
        }
    )
    sessions = pd.concat([sessions.loc[keep], fill], ignore_index=True)
    _, alerts, _ = incident_demo(sessions, stations, START, END)
    signal = alerts.iloc[0]
    assert "в районе" in signal.cause
    assert signal.similar_gaps == 0
    assert pd.isna(signal.remaining_min)

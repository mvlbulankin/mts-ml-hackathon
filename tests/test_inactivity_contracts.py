import pandas as pd

from telecom_analytics.inactivity_contracts import inactivity_gap_contracts


def make_inactivity_sessions() -> pd.DataFrame:
    rows = [
        (1, 10, "2014-09-30 00:00:00", "train"),
        (2, 10, "2014-09-30 02:00:00", "train"),
        (3, 10, "2014-09-30 06:00:00", "train"),
        (4, 20, "2014-09-30 00:00:00", "train"),
        (5, 20, "2014-09-30 01:00:00", "train"),
        (6, 20, "2014-09-30 02:00:00", "train"),
        (7, 10, "2014-10-01 00:00:00", "validation"),
        (8, 10, "2014-10-01 02:00:00", "validation"),
        (9, 20, "2014-10-01 00:00:00", "validation"),
        (10, 20, "2014-10-01 01:00:00", "validation"),
        (11, 30, "2014-10-02 00:00:00", "validation"),
    ]
    sessions = pd.DataFrame(
        rows, columns=["session_id", "station_id", "start_time", "split"]
    )
    sessions["start_time"] = pd.to_datetime(sessions["start_time"])
    sessions["station_id"] = sessions["station_id"].astype("Int32")
    sessions["split"] = pd.Categorical(
        sessions["split"], categories=["train", "validation", "test"]
    )
    return sessions


def make_inactivity_stations() -> pd.DataFrame:
    return pd.DataFrame({"station_id": pd.Series([10, 20, 30], dtype="int32")})


def test_completed_interval_regression_is_separate_from_current_signals() -> None:
    outputs, report = inactivity_gap_contracts(
        make_inactivity_sessions(), make_inactivity_stations()
    )

    assert set(outputs) == {"completed_intervals", "current_intervals", "signal_episodes"}
    completed = outputs["completed_intervals"]
    current = outputs["current_intervals"]
    assert len(completed) == 4
    assert completed["split"].eq("validation").all()
    assert {
        "observed_inactivity_seconds",
        "predicted_observed_inactivity_seconds",
        "alert_threshold_seconds",
    }.issubset(completed.columns)
    assert report["completed"]["metrics"]["gaps"] == 4
    assert report["completed"]["metrics"]["mae"] >= 0
    assert report["completed"]["metrics"]["rmse"] >= 0
    assert current["split"].eq("validation").all()
    assert report["quantile"] == 0.99
    assert report["ml_model_added"] is False
    assert report["november_test_used"] is False


def test_current_hourly_grid_uses_only_past_sessions_and_train_thresholds() -> None:
    outputs, report = inactivity_gap_contracts(
        make_inactivity_sessions(), make_inactivity_stations()
    )
    current = outputs["current_intervals"]

    def row(station_id: int, hour: str) -> pd.Series:
        selected = current.loc[
            (current["station_id"] == station_id)
            & (current["hour_start"] == pd.Timestamp(hour))
        ]
        assert len(selected) == 1
        return selected.iloc[0]

    station_10 = row(10, "2014-10-01 01:00:00")
    assert station_10["last_session_start"] == pd.Timestamp("2014-10-01 00:00:00")
    assert station_10["observed_inactivity_seconds"] == 3600
    station_10_boundary = row(10, "2014-10-01 02:00:00")
    assert station_10_boundary["last_session_start"] == pd.Timestamp("2014-10-01 00:00:00")
    assert station_10_boundary["observed_inactivity_seconds"] == 7200
    assert row(10, "2014-10-01 03:00:00")["observed_inactivity_seconds"] == 3600

    assert row(20, "2014-10-01 02:00:00")["observed_inactivity_seconds"] == 3600
    assert not row(20, "2014-10-01 02:00:00")["is_long_observed_inactivity"]
    assert row(20, "2014-10-01 03:00:00")["observed_inactivity_seconds"] == 7200
    assert row(20, "2014-10-01 03:00:00")["is_long_observed_inactivity"]
    assert row(20, "2014-10-01 03:00:00")["alert_threshold_seconds"] == 3600

    assert not current.loc[
        (current["station_id"] == 30)
        & (current["hour_start"] < pd.Timestamp("2014-10-02 00:00:00"))
    ].shape[0]
    assert not current.loc[
        (current["station_id"] == 30)
        & (current["hour_start"] == pd.Timestamp("2014-10-02 00:00:00"))
    ].shape[0]
    station_30 = row(30, "2014-10-02 01:00:00")
    assert station_30["last_session_start"] == pd.Timestamp("2014-10-02 00:00:00")
    assert station_30["observed_inactivity_seconds"] == 3600
    assert station_30["alert_threshold_seconds"] == report["current"][
        "global_fallback_threshold_seconds"
    ]
    assert report["current"]["alerts"] == current["is_long_observed_inactivity"].sum()
    assert report["current"]["alert_rate"] == (
        current["is_long_observed_inactivity"].sum() / len(current)
    )


def test_session_later_in_the_hour_does_not_remove_signal_at_hour_start() -> None:
    sessions = make_inactivity_sessions()
    stations = make_inactivity_stations()
    original_outputs, _ = inactivity_gap_contracts(sessions, stations)
    same_hour_session = pd.DataFrame(
        {
            "session_id": [12],
            "station_id": pd.Series([20], dtype="Int32"),
            "start_time": pd.to_datetime(["2014-10-01 03:30"]),
            "split": pd.Categorical(["validation"], categories=sessions["split"].cat.categories),
        }
    )

    changed_outputs, _ = inactivity_gap_contracts(
        pd.concat([sessions, same_hour_session], ignore_index=True), stations
    )

    hour = pd.Timestamp("2014-10-01 03:00")
    original = original_outputs["current_intervals"].loc[
        lambda frame: frame["hour_start"].eq(hour) & frame["station_id"].eq(20)
    ].reset_index(drop=True)
    changed = changed_outputs["current_intervals"].loc[
        lambda frame: frame["hour_start"].eq(hour) & frame["station_id"].eq(20)
    ].reset_index(drop=True)
    assert len(original) == 1
    assert original.iloc[0]["is_long_observed_inactivity"]
    pd.testing.assert_frame_equal(original, changed)


def test_hourly_signals_are_grouped_into_episodes_without_merging_new_intervals() -> None:
    sessions = make_inactivity_sessions()
    sessions = sessions.loc[sessions["station_id"].eq(20)].copy()
    same_hour_session = pd.DataFrame(
        {
            "session_id": [12],
            "station_id": pd.Series([20], dtype="Int32"),
            "start_time": pd.to_datetime(["2014-10-01 03:30"]),
            "split": pd.Categorical(["validation"], categories=sessions["split"].cat.categories),
        }
    )
    sessions = pd.concat([sessions, same_hour_session], ignore_index=True)
    stations = pd.DataFrame({"station_id": pd.Series([20], dtype="int32")})

    outputs, report = inactivity_gap_contracts(sessions, stations)

    episodes = outputs["signal_episodes"]
    assert episodes["station_id"].tolist() == [20, 20, 20]
    assert episodes["episode_start_hour"].tolist() == [
        pd.Timestamp("2014-10-01 00:00"),
        pd.Timestamp("2014-10-01 03:00"),
        pd.Timestamp("2014-10-01 05:00"),
    ]
    assert episodes["alert_hours"].tolist() == [1, 1, 739]
    assert report["current"]["episodes"] == {
        "count": 3,
        "stations": 1,
        "median_alert_hours": 1.0,
        "max_alert_hours": 739,
        "right_censored": 1,
        "touches_observation_boundary": 1,
        "new_by_day": [{"day": "2014-10-01", "episodes": 3}],
    }


def test_episode_context_uses_history_available_at_episode_start() -> None:
    sessions = make_inactivity_sessions()
    sessions = sessions.loc[sessions["station_id"].isin([10, 20])].copy()
    same_station_hour_session = pd.DataFrame(
        {
            "session_id": [12],
            "station_id": pd.Series([10], dtype="Int32"),
            "start_time": pd.to_datetime(["2014-09-30 00:30"]),
            "split": pd.Categorical(["train"], categories=sessions["split"].cat.categories),
        }
    )
    sessions = pd.concat([sessions, same_station_hour_session], ignore_index=True)
    stations = pd.DataFrame({"station_id": pd.Series([10, 20], dtype="int32")})

    outputs, _ = inactivity_gap_contracts(
        sessions,
        stations,
        validation_start="2014-10-01 00:00",
        validation_end="2014-10-01 08:00",
    )

    episodes = outputs["signal_episodes"]
    first = episodes.loc[
        episodes["station_id"].eq(20)
        & episodes["episode_start_hour"].eq(pd.Timestamp("2014-10-01 00:00"))
    ].iloc[0]
    assert first["train_gaps"] == 2
    assert not first["used_global_fallback"]
    assert first["first_session_start"] == pd.Timestamp("2014-09-30 00:00")
    assert first["simultaneous_alert_stations"] == 2
    assert first["previous_hour_network_sessions"] == 0
    assert first["previous_24h_network_sessions"] == 7
    assert first["previous_24h_active_stations"] == 2
    assert not first["is_right_censored"]

    last = episodes.loc[
        episodes["station_id"].eq(20)
        & episodes["episode_start_hour"].eq(pd.Timestamp("2014-10-01 03:00"))
    ].iloc[0]
    assert last["touches_observation_boundary"]
    assert last["is_right_censored"]


def test_future_sessions_do_not_change_earlier_signals_or_train_thresholds() -> None:
    sessions = make_inactivity_sessions()
    stations = make_inactivity_stations()
    original_outputs, original_report = inactivity_gap_contracts(sessions, stations)
    repeated_outputs, repeated_report = inactivity_gap_contracts(sessions, stations)

    future = pd.DataFrame(
        {
            "session_id": [12, 13],
            "station_id": pd.Series([20, 20], dtype="Int32"),
            "start_time": pd.to_datetime(["2014-10-05 12:00", "2014-11-01 00:00"]),
            "split": pd.Categorical(
                ["validation", "test"], categories=sessions["split"].cat.categories
            ),
        }
    )
    changed_sessions = pd.concat([sessions, future], ignore_index=True)
    changed_outputs, changed_report = inactivity_gap_contracts(changed_sessions, stations)

    original = original_outputs["current_intervals"]
    changed = changed_outputs["current_intervals"]
    cutoff = pd.Timestamp("2014-10-05 12:00")
    pd.testing.assert_frame_equal(
        original.loc[original["hour_start"] < cutoff].reset_index(drop=True),
        changed.loc[changed["hour_start"] < cutoff].reset_index(drop=True),
    )
    threshold_hour = cutoff + pd.Timedelta(hours=1)
    original_threshold = original.loc[
        (original["station_id"] == 20) & (original["hour_start"] == threshold_hour)
    ].iloc[0]["alert_threshold_seconds"]
    changed_threshold = changed.loc[
        (changed["station_id"] == 20) & (changed["hour_start"] == threshold_hour)
    ].iloc[0]["alert_threshold_seconds"]
    assert original_threshold == changed_threshold == 3600
    assert original_report["current"]["global_fallback_threshold_seconds"] == (
        changed_report["current"]["global_fallback_threshold_seconds"]
    )
    assert changed_outputs["current_intervals"]["split"].eq("validation").all()
    assert changed_report["november_test_used"] is False
    for key in original_outputs:
        pd.testing.assert_frame_equal(original_outputs[key], repeated_outputs[key])
    assert original_report == repeated_report

    episode_keys = ["station_id", "episode_start_hour"]
    context_columns = [
        "last_session_start",
        "alert_threshold_seconds",
        "train_gaps",
        "used_global_fallback",
        "first_session_start",
        "simultaneous_alert_stations",
        "previous_hour_network_sessions",
        "previous_hour_active_stations",
        "previous_24h_network_sessions",
        "previous_24h_active_stations",
    ]
    original_context = original_outputs["signal_episodes"].loc[
        lambda frame: frame["episode_start_hour"].lt(cutoff),
        episode_keys + context_columns,
    ].sort_values(episode_keys, kind="stable")
    changed_context = changed_outputs["signal_episodes"].merge(
        original_context[episode_keys], on=episode_keys, how="inner", validate="one_to_one"
    ).sort_values(episode_keys, kind="stable")
    assert len(changed_context) == len(original_context)
    pd.testing.assert_frame_equal(
        original_context.reset_index(drop=True),
        changed_context.loc[:, episode_keys + context_columns].reset_index(drop=True),
    )


def test_current_examples_are_diverse_and_describe_boundary_limitations() -> None:
    _, report = inactivity_gap_contracts(
        make_inactivity_sessions(), make_inactivity_stations()
    )

    examples = pd.DataFrame(report["current"]["examples"])
    assert not examples.empty
    assert examples["station_id"].is_unique
    assert {
        "station_id",
        "hour_start",
        "last_session_start",
        "observed_inactivity_seconds",
        "alert_threshold_seconds",
    }.issubset(examples.columns)
    assert "right-censored at the dataset boundary" in report["limitation"]
    assert "not confirmed downtime" in report["limitation"]

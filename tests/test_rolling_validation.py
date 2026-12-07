import pandas as pd

from telecom_analytics.rolling_validation import rolling_origin_validation


def make_rolling_sessions() -> pd.DataFrame:
    rows = []
    session_id = 1
    durations = {"user-a": [60.0, 120.0], "user-b": [600.0, 1_200.0]}
    for month in [6, 7, 8, 9, 10, 11]:
        for user_index, user_id in enumerate(["user-a", "user-b"]):
            for session_index in range(2):
                duration = durations[user_id][session_index] + month * 10
                rows.append(
                    (
                        session_id,
                        user_id,
                        10 + user_index * 10 + session_index,
                        pd.Timestamp(2014, month, session_index + 1, 8 + user_index),
                        duration,
                    )
                )
                session_id += 1
    sessions = pd.DataFrame(
        rows,
        columns=["session_id", "user_id", "station_id", "start_time", "duration_seconds"],
    )
    sessions["end_time"] = sessions["start_time"] + pd.to_timedelta(
        sessions["duration_seconds"], unit="s"
    )
    sessions["station_id"] = sessions["station_id"].astype("Int32")
    return sessions


def make_rolling_stations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": pd.Series([10, 11, 20, 21], dtype="int32"),
            "station_latitude": [31.0, 31.01, 31.1, 31.11],
            "station_longitude": [121.0, 121.01, 121.1, 121.11],
        }
    )


def test_rolling_windows_use_fixed_boundaries_and_identical_model_rows() -> None:
    metrics, report = rolling_origin_validation(
        make_rolling_sessions(), make_rolling_stations(), iterations=2
    )

    assert set(report["windows"]) == {"august", "september", "october"}
    assert report["november_test_used"] is False
    assert report["next_station"]["rolling_evaluated"] is False
    assert report["next_station"]["selected_method"] == "transition/persistence"
    assert set(metrics["task"]) == {"duration", "station_load"}
    for task in ["duration", "station_load"]:
        task_windows = metrics.loc[metrics["task"] == task, "window"].unique()
        assert set(task_windows) == {"august", "september", "october"}

    expected_duration_train_rows = {"august": 8, "september": 12, "october": 16}
    expected_load_train_rows = {"august": 5_856, "september": 8_832, "october": 11_712}
    expected_load_validation_rows = {"august": 2_976, "september": 2_880, "october": 2_976}
    for window in ["august", "september", "october"]:
        duration = metrics.loc[
            (metrics["task"] == "duration")
            & (metrics["window"] == window)
            & (metrics["slice"] == "overall")
        ]
        assert set(duration["method"]) == {"global_median", "hierarchical", "catboost"}
        assert duration["rows"].eq(4).all()
        assert duration["train_rows"].eq(expected_duration_train_rows[window]).all()
        assert duration[["mae", "rmse"]].notna().all().all()

        load = metrics.loc[
            (metrics["task"] == "station_load")
            & (metrics["window"] == window)
            & (metrics["slice"] == "overall")
        ]
        assert set(load["method"]) == {"zero", "previous_day", "seasonal_week", "catboost"}
        assert load["rows"].eq(expected_load_validation_rows[window]).all()
        assert load["train_rows"].eq(expected_load_train_rows[window]).all()
        assert load[["mae", "rmse", "wape"]].notna().all().all()
    assert report["next_station"]["november_test_used"] is False


def test_rolling_windows_use_window_start_as_duration_train_cutoff() -> None:
    sessions = make_rolling_sessions()
    unfinished = []
    for index, cutoff in enumerate(
        pd.to_datetime(["2014-08-01", "2014-09-01", "2014-10-01"])
    ):
        row = sessions.iloc[[0]].copy()
        row["session_id"] = 100 + index
        row["start_time"] = cutoff - pd.Timedelta(seconds=10)
        row["end_time"] = cutoff + pd.Timedelta(seconds=10)
        row["duration_seconds"] = 20.0
        unfinished.append(row)
    sessions = pd.concat([sessions, *unfinished], ignore_index=True)

    metrics, _ = rolling_origin_validation(sessions, make_rolling_stations(), iterations=2)

    duration = metrics.loc[
        (metrics["task"] == "duration") & (metrics["slice"] == "overall")
    ]
    # Завершённые к следующим окнам сессии входят в train повторно.
    expected_train_rows = {"august": 8, "september": 13, "october": 18}
    for window, expected in expected_train_rows.items():
        rows = duration.loc[duration["window"] == window, "train_rows"]
        assert rows.eq(expected).all()


def test_decisions_use_mean_two_of_three_and_critical_slices() -> None:
    metrics, report = rolling_origin_validation(
        make_rolling_sessions(), make_rolling_stations(), iterations=2
    )

    rules = {
        "duration": {
            "baselines": ["global_median", "hierarchical"],
            "metrics": ["mae", "rmse"],
            "fallback": "hierarchical",
        },
        "station_load": {
            "baselines": ["zero", "previous_day", "seasonal_week"],
            "metrics": ["mae", "rmse", "wape"],
            "fallback": "zero",
        },
    }
    assert set(report["decisions"]) == set(rules)
    for task, rule in rules.items():
        decision = report["decisions"][task]
        overall = metrics.loc[
            (metrics["task"] == task) & (metrics["slice"] == "overall")
        ]
        metric_names = rule["metrics"]
        average = overall.groupby("method")[metric_names].mean()
        expected_average_improvement = all(
            average.loc["catboost", metric] < average.loc[baseline, metric]
            for baseline in rule["baselines"]
            for metric in metric_names
        )
        expected_windows = {}
        for window, group in overall.groupby("window"):
            by_method = group.set_index("method")
            expected_windows[window] = all(
                by_method.loc["catboost", metric] < by_method.loc[baseline, metric]
                for baseline in rule["baselines"]
                for metric in metric_names
            )
        expected_critical = True
        for window in ["august", "september", "october"]:
            if task == "duration":
                critical = metrics.loc[
                    (metrics["task"] == task)
                    & (metrics["window"] == window)
                    & metrics["slice"].str.startswith("user_activity_")
                ]
                for _, candidate in critical.loc[critical["method"] == "catboost"].iterrows():
                    if candidate["rows"] == 0:
                        continue
                    baseline = critical.loc[
                        (critical["method"] == "hierarchical")
                        & (critical["slice"] == candidate["slice"])
                    ].iloc[0]
                    expected_critical &= candidate["rmse"] <= baseline["rmse"]
            else:
                critical = metrics.loc[
                    (metrics["task"] == task)
                    & (metrics["window"] == window)
                    & (metrics["slice"] == "active_hours")
                ].set_index("method")
                if critical.loc["catboost", "rows"] > 0:
                    expected_critical &= all(
                        critical.loc["catboost", metric] <= critical.loc[baseline, metric]
                        for baseline in rule["baselines"]
                        for metric in metric_names
                    )
        expected_accepted = (
            expected_average_improvement
            and sum(expected_windows.values()) >= 2
            and expected_critical
        )

        assert decision["average_improved"] == expected_average_improvement
        assert decision["window_improvements"] == expected_windows
        assert decision["windows_improved"] == sum(expected_windows.values())
        assert decision["critical_slice_stable"] == expected_critical
        assert decision["accepted"] == expected_accepted
        assert decision["selected_method"] == (
            "catboost" if expected_accepted else rule["fallback"]
        )
        for method, values in decision["average_metrics"].items():
            for metric in metric_names:
                assert values[metric] == average.loc[method, metric]
        for baseline in rule["baselines"]:
            for metric in metric_names:
                expected_delta = average.loc["catboost", metric] - average.loc[baseline, metric]
                assert decision["average_deltas"][baseline][metric] == expected_delta
                assert (expected_delta < 0) == (
                    average.loc["catboost", metric] < average.loc[baseline, metric]
                )


def test_future_october_changes_do_not_affect_earlier_windows_or_determinism() -> None:
    sessions = make_rolling_sessions()
    stations = make_rolling_stations()
    original, original_report = rolling_origin_validation(sessions, stations, iterations=2)
    repeated, repeated_report = rolling_origin_validation(sessions, stations, iterations=2)

    changed_sessions = sessions.copy()
    october = changed_sessions["start_time"].dt.month == 10
    changed_sessions.loc[october, "duration_seconds"] += 50_000
    changed_sessions.loc[october, "station_id"] = 99
    changed_sessions.loc[october, "end_time"] = changed_sessions.loc[
        october, "start_time"
    ] + pd.to_timedelta(
        changed_sessions.loc[october, "duration_seconds"], unit="s"
    )
    changed, _ = rolling_origin_validation(changed_sessions, stations, iterations=2)

    early_windows = original["window"].isin(["august", "september"])
    pd.testing.assert_frame_equal(
        original.loc[early_windows].reset_index(drop=True),
        changed.loc[early_windows].reset_index(drop=True),
    )
    october_rows = original["window"] == "october"
    assert not original.loc[october_rows].reset_index(drop=True).equals(
        changed.loc[october_rows].reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(original, repeated)
    assert original_report == repeated_report

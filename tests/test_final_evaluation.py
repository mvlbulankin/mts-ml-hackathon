import pandas as pd
from test_rolling_validation import make_rolling_sessions, make_rolling_stations

from telecom_analytics.final_evaluation import final_november_evaluation


def make_final_sessions() -> pd.DataFrame:
    sessions = make_rolling_sessions()
    sessions["latitude"] = 31.0 + sessions["station_id"].astype("float64") * 0.001
    sessions["longitude"] = 121.0 + sessions["station_id"].astype("float64") * 0.001
    return sessions


def test_final_evaluation_uses_june_october_train_and_november_rows() -> None:
    metrics, report = final_november_evaluation(
        make_final_sessions(), make_rolling_stations(), iterations=2
    )

    duration = metrics.loc[
        (metrics["task"] == "duration") & (metrics["slice"] == "overall")
    ]
    assert set(duration["method"]) == {"global_median", "hierarchical", "catboost"}
    assert duration["train_rows"].eq(20).all()
    assert duration["rows"].eq(4).all()
    assert duration[["mae", "rmse"]].notna().all().all()

    load = metrics.loc[
        (metrics["task"] == "station_load") & (metrics["slice"] == "overall")
    ]
    assert set(load["method"]) == {"zero", "previous_day", "seasonal_week", "catboost"}
    assert load["train_rows"].eq(14_688).all()
    assert load["rows"].eq(2_880).all()
    assert load[["mae", "rmse", "wape"]].notna().all().all()

    assert report["evaluation_start"] == "2014-11-01"
    assert report["evaluation_end"] == "2014-12-01"
    assert report["november_evaluation_count"] == 1
    assert report["decisions"]["duration"] == "catboost"
    assert report["decisions"]["station_load"] == "catboost"
    assert report["next_station"]["selected_method"] == "transition/persistence"
    assert report["next_station"]["ml_evaluated"] is False
    for method in ["station_transition", "persistence", "global_popularity"]:
        assert report["next_station"]["metrics"][method]["rows"] == 2
    assert report["inactivity"]["completed"]["metrics"]["gaps"] == 4
    assert report["inactivity"]["current"]["rows"] > 0
    assert report["inactivity"]["current"]["episodes"]["count"] >= 0
    assert report["inactivity"]["current"]["episodes"]["right_censored"] >= 0
    assert report["movement"]["precision_recall_reported"] is False
    assert report["clustering"]["final_test_metric"] is False

    uncertainty = report["uncertainty"]
    assert uncertainty["method"] == (
        "paired percentile cluster bootstrap on fixed November predictions"
    )
    assert uncertainty["n_bootstrap"] == 1_000
    assert uncertainty["cluster_units"] == {
        "duration": "user_id",
        "station_load": "station_id",
    }
    duration_ci = pd.DataFrame(uncertainty["duration_vs_hierarchical"])
    assert set(duration_ci["metric"]) == {"mae", "rmse"}
    assert duration_ci["baseline"].eq("hierarchical").all()
    load_ci = pd.DataFrame(uncertainty["station_load_vs_zero"])
    assert set(load_ci["metric"]) == {"mae", "rmse", "wape"}
    assert load_ci["baseline"].eq("zero").all()
    assert load_ci["rows"].eq(2_880).all()


def test_final_evaluation_uses_november_start_as_duration_train_cutoff() -> None:
    sessions = make_final_sessions()
    cutoff = pd.Timestamp("2014-11-01")
    unfinished = sessions.iloc[[0]].copy()
    unfinished["session_id"] = 1_000
    unfinished["start_time"] = cutoff - pd.Timedelta(seconds=10)
    unfinished["end_time"] = cutoff + pd.Timedelta(seconds=10)
    unfinished["duration_seconds"] = 20.0
    sessions = pd.concat([sessions, unfinished], ignore_index=True)

    metrics, _ = final_november_evaluation(sessions, make_rolling_stations(), iterations=2)

    duration = metrics.loc[
        (metrics["task"] == "duration") & (metrics["slice"] == "overall")
    ]
    assert duration["train_rows"].eq(20).all()


def test_final_evaluation_has_critical_slices_and_ignores_december() -> None:
    sessions = make_final_sessions()
    original, original_report = final_november_evaluation(
        sessions, make_rolling_stations(), iterations=2
    )
    repeated, repeated_report = final_november_evaluation(
        sessions, make_rolling_stations(), iterations=2
    )

    activity_slices = {
        "user_activity_cold",
        "user_activity_low",
        "user_activity_medium",
        "user_activity_high",
    }
    assert activity_slices.issubset(original["slice"])
    assert {"active_hours", "zero_hours", "station_popularity_low"}.issubset(
        original["slice"]
    )
    assert original_report["inactivity"]["november_test_used"] is True
    assert original_report["feature_selection_frozen"] is True
    assert original_report["seed"] == 42
    assert original_report["iterations"] == 2

    december = sessions.loc[sessions["start_time"].dt.month == 11].copy()
    december["session_id"] = range(1_000, 1_000 + len(december))
    december["start_time"] += pd.Timedelta(days=31)
    december["end_time"] += pd.Timedelta(days=31)
    with_december = pd.concat([sessions, december], ignore_index=True)
    changed, changed_report = final_november_evaluation(
        with_december, make_rolling_stations(), iterations=2
    )

    pd.testing.assert_frame_equal(original, repeated)
    assert original_report == repeated_report
    pd.testing.assert_frame_equal(original, changed)
    assert original_report == changed_report

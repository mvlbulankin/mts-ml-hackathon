import pandas as pd

from telecom_analytics.clustering_stability import cluster_temporal_stability

MONTH_ACTIVE_DAYS = {
    8: [1, 4, 5, 6],
    9: [1, 2, 3, 4],
    10: [1, 2, 3, 6],
    11: [3, 4, 5, 6],
}


def make_cluster_stability_sessions() -> pd.DataFrame:
    rows = []
    session_id = 1
    for month in [8, 9, 10, 11]:
        for user_index in range(12):
            heavy = user_index >= 6
            session_count = 20 if heavy else 2
            for session_index in range(session_count):
                rows.append(
                    {
                        "session_id": session_id,
                        "user_id": f"user-{user_index:02d}",
                        "station_id": 10 + session_index % (3 if heavy else 1),
                        "duration_seconds": (
                            500.0 + user_index * 10 + session_index % 3
                            if heavy
                            else 100.0 + user_index * 5
                        ),
                        "start_time": pd.Timestamp(
                            2014,
                            month,
                            MONTH_ACTIVE_DAYS[month][session_index % (4 if heavy else 1)],
                            6 + session_index % 12 if heavy else 8,
                        ),
                        "split": "train",
                    }
                )
                session_id += 1
    sessions = pd.DataFrame(rows)
    sessions["station_id"] = sessions["station_id"].astype("Int32")
    return sessions


def test_monthly_partitions_common_user_ari_and_november_exclusion() -> None:
    assignments, report = cluster_temporal_stability(
        make_cluster_stability_sessions(), seed=42
    )

    assert set(assignments["month"]) == {"august", "september", "october"}
    assert not assignments.duplicated(["month", "user_id"]).any()
    assert set(report["comparisons"]) == {"august__september", "september__october"}
    for month in ["august", "september", "october"]:
        assert report["months"][month]["users"] == 12
        assert report["months"][month]["selected_clusters"] == 2
        assert report["months"][month]["selected_silhouette"] > 0.8
        assert assignments.loc[assignments["month"] == month, "user_id"].nunique() == 12
    for comparison in report["comparisons"].values():
        assert comparison["common_users"] == 12
        assert comparison["left_only_users"] == 0
        assert comparison["right_only_users"] == 0
        assert comparison["ari"] == 1.0


def test_profile_matching_ignores_cluster_label_permutation() -> None:
    sessions = make_cluster_stability_sessions()
    september = sessions["start_time"].dt.month == 9
    sessions.loc[september, "user_id"] = sessions.loc[september, "user_id"].map(
        lambda user_id: f"other-{11 - int(user_id[-2:]):02d}"
    )

    _, report = cluster_temporal_stability(sessions, seed=42)

    comparison = report["comparisons"]["august__september"]
    assert comparison["common_users"] == 0
    assert comparison["ari"] is None
    matches = sorted(comparison["profile_matches"], key=lambda match: match["left_cluster"])
    assert [(match["left_cluster"], match["right_cluster"]) for match in matches] == [
        (0, 1),
        (1, 0),
    ]
    for match in matches:
        assert abs(match["profile_distance"]) < 1e-12
        assert match["left_profile"]["session_count"] == match["right_profile"][
            "session_count"
        ]
        assert match["left_profile"]["unique_stations"] == match["right_profile"][
            "unique_stations"
        ]
    assert len(report["profiles"]) == 6


def test_ari_uses_only_users_present_in_both_months() -> None:
    sessions = make_cluster_stability_sessions()
    sessions = sessions.loc[
        ~(
            (sessions["start_time"].dt.month == 10)
            & (sessions["user_id"] == "user-00")
        )
    ]

    assignments, report = cluster_temporal_stability(sessions, seed=42)

    comparison = report["comparisons"]["september__october"]
    assert comparison["common_users"] == 11
    assert comparison["left_only_users"] == 1
    assert comparison["right_only_users"] == 0
    assert comparison["ari"] == 1.0
    assert assignments.loc[assignments["month"] == "october", "user_id"].nunique() == 11


def test_fixed_seed_is_reproducible_and_november_does_not_change_results() -> None:
    sessions = make_cluster_stability_sessions()
    with_november, with_november_report = cluster_temporal_stability(sessions, seed=42)
    repeated, repeated_report = cluster_temporal_stability(sessions, seed=42)
    without_november, without_november_report = cluster_temporal_stability(
        sessions.loc[sessions["start_time"].dt.month < 11], seed=42
    )

    pd.testing.assert_frame_equal(with_november, repeated)
    assert with_november_report == repeated_report
    pd.testing.assert_frame_equal(with_november, without_november)
    assert with_november_report == without_november_report

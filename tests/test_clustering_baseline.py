import numpy as np
import pandas as pd

from telecom_baseline.clustering_baseline import RAW_FEATURES, select_user_clusters


def test_user_clustering_selects_a_deterministic_partition() -> None:
    rows = []
    for index in range(12):
        heavy = index >= 6
        rows.append(
            {
                "session_count": 100 if heavy else 5,
                "active_days": 20 if heavy else 2,
                "unique_stations": 30 if heavy else 2,
                "sessions_per_active_day": 5.0 if heavy else 2.5,
                "total_duration_seconds": 50000.0 if heavy else 500.0,
                "median_duration_seconds": 500.0 if heavy else 100.0,
                "mean_duration_seconds": 500.0 if heavy else 100.0,
                "missing_coordinate_ratio": 0.1,
                "weekend_session_ratio": 0.2 if heavy else 0.8,
                "night_session_ratio": 0.1 + index * 0.01,
            }
        )
    features = pd.DataFrame(rows, columns=RAW_FEATURES)

    labels, evaluations, best_k = select_user_clusters(
        features, min_clusters=2, max_clusters=3, n_init=5, seed=42
    )

    assert len(labels) == len(features)
    assert best_k == 2
    assert np.all(labels[:6] == labels[0])
    assert np.all(labels[6:] == labels[6])
    assert labels[0] != labels[6]
    assert len(evaluations) == 2

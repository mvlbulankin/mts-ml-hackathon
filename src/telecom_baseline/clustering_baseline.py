from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from telecom_baseline.evaluation import sql_string, write_json
from telecom_baseline.m1_config import M1Settings

LOGGER = logging.getLogger(__name__)

RAW_FEATURES = [
    "session_count",
    "active_days",
    "unique_stations",
    "sessions_per_active_day",
    "total_duration_seconds",
    "median_duration_seconds",
    "mean_duration_seconds",
    "missing_coordinate_ratio",
    "weekend_session_ratio",
    "night_session_ratio",
]
LOG_FEATURES = {
    "session_count",
    "active_days",
    "unique_stations",
    "sessions_per_active_day",
    "total_duration_seconds",
    "median_duration_seconds",
    "mean_duration_seconds",
}


def model_matrix(features: pd.DataFrame) -> np.ndarray:
    matrix = features.loc[:, RAW_FEATURES].copy().astype("float64")
    for column in LOG_FEATURES:
        matrix[column] = np.log1p(matrix[column].clip(lower=0))
    return matrix.to_numpy(dtype="float64")


def select_user_clusters(
    features: pd.DataFrame,
    *,
    min_clusters: int,
    max_clusters: int,
    n_init: int,
    seed: int,
) -> tuple[np.ndarray, list[dict], int]:
    matrix = model_matrix(features)
    scaled = StandardScaler().fit_transform(matrix)
    upper = min(max_clusters, len(features) - 1)
    if upper < min_clusters:
        raise ValueError("Not enough users for the requested cluster range")

    best_score = -np.inf
    best_k = min_clusters
    best_labels: np.ndarray | None = None
    evaluations = []
    for cluster_count in range(min_clusters, upper + 1):
        model = KMeans(n_clusters=cluster_count, n_init=n_init, random_state=seed)
        labels = model.fit_predict(scaled)
        silhouette = float(silhouette_score(scaled, labels))
        evaluations.append(
            {
                "clusters": cluster_count,
                "silhouette": silhouette,
                "inertia": float(model.inertia_),
            }
        )
        if silhouette > best_score:
            best_score = silhouette
            best_k = cluster_count
            best_labels = labels

    if best_labels is None:
        raise RuntimeError("No clustering model was fitted")
    return best_labels, evaluations, best_k


def run_user_clustering(settings: M1Settings) -> dict:
    settings.ensure_directories()
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE VIEW sessions AS SELECT * FROM read_parquet("
            f"{sql_string(settings.m0.sessions_glob)})"
        )
        features = connection.execute(
            """
            SELECT user_id,
                   COUNT(*)::INTEGER AS session_count,
                   COUNT(DISTINCT CAST(start_time AS DATE))::INTEGER AS active_days,
                   COUNT(DISTINCT station_id)::INTEGER AS unique_stations,
                   COUNT(*) / COUNT(DISTINCT CAST(start_time AS DATE)) AS sessions_per_active_day,
                   SUM(duration_seconds) FILTER (WHERE duration_seconds >= 0)
                       AS total_duration_seconds,
                   MEDIAN(duration_seconds) FILTER (WHERE duration_seconds >= 0)
                       AS median_duration_seconds,
                   AVG(duration_seconds) FILTER (WHERE duration_seconds >= 0)
                       AS mean_duration_seconds,
                   AVG(CASE WHEN station_id IS NULL THEN 1.0 ELSE 0.0 END)
                       AS missing_coordinate_ratio,
                   AVG(CASE WHEN DAYOFWEEK(start_time) IN (0, 6) THEN 1.0 ELSE 0.0 END)
                       AS weekend_session_ratio,
                   AVG(CASE WHEN DATE_PART('hour', start_time) < 6 THEN 1.0 ELSE 0.0 END)
                       AS night_session_ratio
            FROM sessions
            WHERE split = 'train' AND user_id IS NOT NULL
            GROUP BY user_id
            ORDER BY user_id
            """
        ).fetchdf()

    labels, evaluations, best_k = select_user_clusters(
        features,
        min_clusters=settings.min_clusters,
        max_clusters=settings.max_clusters,
        n_init=settings.n_init,
        seed=settings.m0.seed,
    )
    clustered = features.copy()
    clustered["cluster"] = labels.astype("int32")
    profiles = clustered.groupby("cluster")[RAW_FEATURES].mean().reset_index()
    profiles.insert(
        1, "users", clustered["cluster"].value_counts().sort_index().to_numpy(dtype="int32")
    )
    best_silhouette = next(item["silhouette"] for item in evaluations if item["clusters"] == best_k)

    clustered.to_parquet(
        settings.prediction_dir / "user_clusters.parquet", index=False, compression="zstd"
    )
    profiles.to_csv(settings.report_dir / "user_cluster_profiles.csv", index=False)
    report = {
        "method": "log-scaled user aggregates, StandardScaler and KMeans",
        "selection": "maximum train silhouette",
        "selected_clusters": best_k,
        "selected_silhouette": best_silhouette,
        "users": len(clustered),
        "evaluations": evaluations,
        "cluster_sizes": {
            str(key): int(value) for key, value in clustered["cluster"].value_counts().items()
        },
    }
    write_json(report, settings.report_dir / "user_clustering.json")
    LOGGER.info("User clustering: k=%s, silhouette=%.4f", best_k, best_silhouette)
    return report

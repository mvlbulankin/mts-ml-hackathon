from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from telecom_baseline.data import SPLIT_BOUNDARIES
from telecom_baseline.metrics import ranking_metrics, regression_metrics

# ---------------------------------------------------------------------------
# Session duration
# ---------------------------------------------------------------------------


def predict_duration_from_medians(
    evaluation: pd.DataFrame,
    station_hour_medians: pd.DataFrame,
    station_medians: pd.DataFrame,
    hour_medians: pd.DataFrame,
    global_median: float,
) -> pd.DataFrame:
    """Выбирает прогноз по иерархии: станция-час → станция → час → глобальная медиана."""
    result = evaluation.merge(
        station_hour_medians,
        on=["station_id", "hour"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    result = result.merge(
        station_medians, on="station_id", how="left", validate="many_to_one", sort=False
    )
    result = result.merge(hour_medians, on="hour", how="left", validate="many_to_one", sort=False)
    result["predicted_duration_seconds"] = (
        result["station_hour_prediction"]
        .fillna(result["station_prediction"])
        .fillna(result["hour_prediction"])
        .fillna(global_median)
    )
    conditions = [
        result["station_hour_prediction"].notna(),
        result["station_prediction"].notna(),
        result["hour_prediction"].notna(),
    ]
    result["baseline_level"] = np.select(
        conditions, ["station_hour", "station", "hour"], default="global"
    )
    return result


def completed_duration_train(sessions: pd.DataFrame, train_end=None) -> pd.DataFrame:
    """Берём длительности, которые уже известны к началу проверки."""
    train = (sessions["split"] == "train") & (sessions["duration_seconds"] >= 0)
    if train_end is None:
        train_end = sessions.loc[sessions["split"].isin(["validation", "test"]), "start_time"].min()
    if pd.notna(train_end):
        if "end_time" in sessions:
            ends = sessions["end_time"]
        else:
            ends = sessions["start_time"] + pd.to_timedelta(sessions["duration_seconds"], unit="s")
        train &= ends <= pd.Timestamp(train_end)
    return sessions.loc[train]


def duration_baseline(sessions: pd.DataFrame, *, train_end=None) -> tuple[pd.DataFrame, dict]:
    """Предсказывает длительность по иерархическим медианам обучающей выборки."""
    sessions = sessions.loc[
        :, ["session_id", "station_id", "split", "duration_seconds", "start_time"]
    ].copy()
    sessions["hour"] = sessions["start_time"].dt.hour.astype("int32")
    train = completed_duration_train(sessions, train_end)
    train_with_stations = train.loc[train["station_id"].notna()]

    station_hour_medians = (
        train_with_stations.groupby(["station_id", "hour"], observed=True)["duration_seconds"]
        .median()
        .rename("station_hour_prediction")
        .reset_index()
    )
    station_medians = (
        train_with_stations.groupby("station_id", observed=True)["duration_seconds"]
        .median()
        .rename("station_prediction")
        .reset_index()
    )
    hour_medians = (
        train.groupby("hour", observed=True)["duration_seconds"]
        .median()
        .rename("hour_prediction")
        .reset_index()
    )
    global_median = float(train["duration_seconds"].median())
    evaluation = (
        sessions.loc[
            sessions["split"].isin(["validation", "test"])
            & (sessions["duration_seconds"] >= 0),
            ["session_id", "station_id", "split", "duration_seconds", "hour"],
        ]
        .sort_values("session_id", kind="stable")
        .reset_index(drop=True)
    )
    predictions = predict_duration_from_medians(
        evaluation,
        station_hour_medians,
        station_medians,
        hour_medians,
        global_median,
    )

    metrics = {}
    for split, group in predictions.groupby("split", sort=True, observed=True):
        metrics[split] = {
            "hierarchical": regression_metrics(
                group["duration_seconds"], group["predicted_duration_seconds"]
            ),
            "global_median": regression_metrics(
                group["duration_seconds"],
                np.full(len(group), global_median, dtype="float64"),
            ),
        }
    report = {
        "method": "hierarchical train medians: station-hour, station, hour, global",
        "global_train_median_seconds": global_median,
        "metrics": metrics,
        "fallback_usage": {
            split: group["baseline_level"].value_counts().to_dict()
            for split, group in predictions.groupby("split", sort=True, observed=True)
        },
    }
    output_columns = [
        "session_id",
        "split",
        "duration_seconds",
        "predicted_duration_seconds",
        "baseline_level",
    ]
    return predictions.loc[:, output_columns], report


# ---------------------------------------------------------------------------
# Next station
# ---------------------------------------------------------------------------


def build_candidate_map(
    transitions: pd.DataFrame, top_k: int
) -> tuple[dict[int, list[int]], list[int]]:
    """Ранжирует кандидатов по частоте на обучении, дополняя список популярными станциями."""
    global_frame = (
        transitions.groupby("next_station_id", as_index=False)["transition_count"]
        .sum()
        .sort_values(
            ["transition_count", "next_station_id"],
            ascending=[False, True],
            kind="stable",
        )
    )
    global_candidates = [int(value) for value in global_frame["next_station_id"][:top_k]]

    candidate_map: dict[int, list[int]] = {}
    ordered = transitions.sort_values(
        ["current_station_id", "transition_count", "next_station_id"],
        ascending=[True, False, True],
        kind="stable",
    )
    for current_station_id, group in ordered.groupby("current_station_id", sort=False):
        candidates: list[int] = []
        for value in group["next_station_id"]:
            station_id = int(value)
            if station_id not in candidates:
                candidates.append(station_id)
            if len(candidates) == top_k:
                break
        for station_id in global_candidates:
            if station_id not in candidates:
                candidates.append(station_id)
            if len(candidates) == top_k:
                break
        candidate_map[int(current_station_id)] = candidates[:top_k]
    return candidate_map, global_candidates


def prediction_matrix(
    station_ids: np.ndarray, candidate_map: dict[int, list[int]], default: list[int], top_k: int
) -> np.ndarray:
    rows = []
    for station_id in station_ids:
        row = candidate_map.get(int(station_id), default)[:top_k]
        rows.append(row + [-1] * (top_k - len(row)))
    return np.asarray(rows, dtype="int32")


def next_station_baseline(
    sessions: pd.DataFrame, top_k: int = 5
) -> tuple[pd.DataFrame, dict]:
    """Ранжирует следующие станции по переходам на обучении и сравнивает с простыми правилами."""
    sessions = sessions.loc[
        :, ["session_id", "user_id", "station_id", "split", "start_time"]
    ]
    ordered = sessions.loc[sessions["station_id"].notna() & sessions["user_id"].notna()].copy()
    ordered = ordered.sort_values(
        ["user_id", "start_time", "session_id"], kind="stable"
    ).reset_index(drop=True)
    by_user = ordered.groupby("user_id", sort=False, observed=True)
    ordered["next_station_id"] = by_user["station_id"].shift(-1)
    ordered["next_split"] = by_user["split"].shift(-1)

    targets = ordered.loc[
        ordered["next_station_id"].notna()
        & (ordered["split"] == ordered["next_split"])
        & ordered["split"].isin(["train", "validation", "test"]),
        ["session_id", "station_id", "next_station_id", "split"],
    ].rename(columns={"station_id": "current_station_id"})
    targets = targets.sort_values("session_id", kind="stable").reset_index(drop=True)
    targets["current_station_id"] = targets["current_station_id"].astype("int32")
    targets["next_station_id"] = targets["next_station_id"].astype("int32")

    transitions = (
        targets.loc[targets["split"] == "train"]
        .groupby(["current_station_id", "next_station_id"], observed=True)
        .size()
        .rename("transition_count")
        .reset_index()
    )
    evaluation = targets.loc[targets["split"].isin(["validation", "test"])].reset_index(
        drop=True
    )
    candidate_map, global_candidates = build_candidate_map(transitions, top_k)
    persistence_map = {
        int(station_id): [int(station_id)]
        + [value for value in global_candidates if value != int(station_id)]
        for station_id in evaluation["current_station_id"].unique()
    }
    global_row = (global_candidates + [-1] * top_k)[:top_k]

    reports = {}
    prediction_parts = []
    for split, group in evaluation.groupby("split", sort=True, observed=True):
        target = group["next_station_id"].to_numpy(dtype="int32")
        current = group["current_station_id"].to_numpy(dtype="int32")
        transition_matrix = prediction_matrix(current, candidate_map, global_candidates, top_k)
        persistence_matrix = prediction_matrix(current, persistence_map, global_candidates, top_k)
        global_matrix = np.tile(np.asarray(global_row, dtype="int32"), (len(group), 1))
        change_mask = current != target
        changes_only = (
            ranking_metrics(target[change_mask], transition_matrix[change_mask])
            if change_mask.any()
            else None
        )
        reports[split] = {
            "station_transition": ranking_metrics(target, transition_matrix),
            "station_transition_changes_only": changes_only,
            "same_station_target_ratio": float((~change_mask).mean()),
            "global_popularity": ranking_metrics(target, global_matrix),
            "persistence": ranking_metrics(target, persistence_matrix),
            "station_specific_coverage": float(
                np.mean([int(value) in candidate_map for value in current])
            ),
        }
        split_predictions = group.loc[:, ["session_id", "split", "next_station_id"]].copy()
        for rank in range(top_k):
            split_predictions[f"predicted_station_{rank + 1}"] = transition_matrix[:, rank]
        prediction_parts.append(split_predictions)

    report = {
        "method": "train current-station transition frequencies with global popularity fallback",
        "top_k": top_k,
        "global_candidates": global_candidates,
        "train_transitions": int(transitions["transition_count"].sum()),
        "metrics": reports,
    }
    return pd.concat(prediction_parts, ignore_index=True), report


# ---------------------------------------------------------------------------
# Station load
# ---------------------------------------------------------------------------


def _load_metrics(frame: pd.DataFrame, prediction_column: str | None) -> dict:
    reports = {}
    for split, group in frame.groupby("split", sort=True, observed=True):
        actual = group["session_count"].to_numpy(dtype="float64")
        predicted = (
            np.zeros(len(group), dtype="float64")
            if prediction_column is None
            else group[prediction_column].to_numpy(dtype="float64")
        )
        errors = predicted - actual
        denominator = np.abs(actual).sum()
        reports[split] = {
            "rows": len(group),
            "mae": float(np.abs(errors).mean()),
            "rmse": float(np.sqrt(np.square(errors).mean())),
            "wape": float(np.abs(errors).sum() / denominator) if denominator > 0 else None,
            "actual_sessions": int(group["session_count"].sum()),
            "actual_zero_ratio": float((group["session_count"] == 0).mean()),
        }
    return reports


def _station_hour_grid(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    end: str | pd.Timestamp | None = None,
    validation_start: str | pd.Timestamp | None = None,
    test_start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Строит полную сетку станция-час с фактическим числом начатых сессий."""
    sessions = sessions.loc[sessions["station_id"].notna(), ["station_id", "start_time"]].copy()
    sessions["hour_start"] = sessions["start_time"].dt.floor("h")
    observed = (
        sessions.groupby(["station_id", "hour_start"], observed=True)
        .size()
        .rename("session_count")
        .reset_index()
    )

    grid_end = pd.Timestamp(SPLIT_BOUNDARIES["test_end"] if end is None else end)
    hours = pd.date_range(
        start=pd.Timestamp(SPLIT_BOUNDARIES["train_start"]),
        end=grid_end - pd.Timedelta(hours=1),
        freq="h",
        name="hour_start",
    )
    station_hours = stations.loc[:, ["station_id"]].merge(hours.to_frame(), how="cross")
    station_hours = station_hours.merge(
        observed,
        on=["station_id", "hour_start"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    station_hours["session_count"] = station_hours["session_count"].fillna(0).astype("int32")
    validation_start = pd.Timestamp(
        SPLIT_BOUNDARIES["validation_start"] if validation_start is None else validation_start
    )
    test_start = pd.Timestamp(SPLIT_BOUNDARIES["test_start"] if test_start is None else test_start)
    station_hours["split"] = np.select(
        [
            station_hours["hour_start"] < validation_start,
            station_hours["hour_start"] < test_start,
        ],
        ["train", "validation"],
        default="test",
    )
    return station_hours.sort_values(["station_id", "hour_start"], kind="stable").reset_index(
        drop=True
    )


def load_baseline(
    sessions: pd.DataFrame, stations: pd.DataFrame, seasonal_lag_hours: int = 168
) -> tuple[pd.DataFrame, dict]:
    """Сравнивает сезонные прогнозы за день и неделю с нулевым на сетке станция-час."""
    station_hours = _station_hour_grid(sessions, stations)
    by_station = station_hours.groupby("station_id", sort=False)
    station_hours["predicted_session_count"] = by_station["session_count"].shift(
        seasonal_lag_hours
    )
    station_hours["previous_day_prediction"] = by_station["session_count"].shift(24)
    scored = station_hours.loc[
        station_hours["split"].isin(["validation", "test"])
        & station_hours["predicted_session_count"].notna()
        & station_hours["previous_day_prediction"].notna()
    ].copy()
    scored["predicted_session_count"] = scored["predicted_session_count"].astype("int32")
    scored["previous_day_prediction"] = scored["previous_day_prediction"].astype("int32")

    report = {
        "method": "comparison of seasonal-week, previous-day and zero baselines",
        "seasonal_lag_hours": seasonal_lag_hours,
        "previous_day_lag_hours": 24,
        "target": "sessions started per station-hour, including zero-activity hours",
        "metrics": {
            "seasonal_week": _load_metrics(scored, "predicted_session_count"),
            "previous_day": _load_metrics(scored, "previous_day_prediction"),
            "zero": _load_metrics(scored, None),
        },
        "coverage": (
            station_hours.groupby("split", observed=True)
            .agg(
                station_hours=("session_count", "size"),
                sessions=("session_count", "sum"),
                stations=("station_id", "nunique"),
            )
            .reset_index()
            .to_dict(orient="records")
        ),
    }
    return scored, report


# ---------------------------------------------------------------------------
# User clustering
# ---------------------------------------------------------------------------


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
    min_clusters: int = 2,
    max_clusters: int = 8,
    n_init: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, list[dict], int]:
    """Выбирает число кластеров KMeans по максимальному силуэту на обучающей выборке."""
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
            {"clusters": cluster_count, "silhouette": silhouette, "inertia": float(model.inertia_)}
        )
        if silhouette > best_score:
            best_score = silhouette
            best_k = cluster_count
            best_labels = labels

    if best_labels is None:
        raise RuntimeError("No clustering model was fitted")
    return best_labels, evaluations, best_k


def user_clustering(
    sessions: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Строит профили на обучающей выборке, логарифмирует, масштабирует и кластеризует."""
    sessions = sessions.loc[
        (sessions["split"] == "train") & sessions["user_id"].notna(),
        ["user_id", "start_time", "station_id", "duration_seconds"],
    ].copy()
    sessions["active_date"] = sessions["start_time"].dt.normalize()
    sessions["valid_duration"] = sessions["duration_seconds"].where(
        sessions["duration_seconds"] >= 0
    )
    sessions["missing_coordinate"] = sessions["station_id"].isna()
    sessions["weekend_session"] = sessions["start_time"].dt.day_of_week >= 5
    sessions["night_session"] = sessions["start_time"].dt.hour < 6

    features = (
        sessions.groupby("user_id", sort=True, observed=True)
        .agg(
            session_count=("start_time", "size"),
            active_days=("active_date", "nunique"),
            unique_stations=("station_id", "nunique"),
            total_duration_seconds=("valid_duration", lambda values: values.sum(min_count=1)),
            median_duration_seconds=("valid_duration", "median"),
            mean_duration_seconds=("valid_duration", "mean"),
            missing_coordinate_ratio=("missing_coordinate", "mean"),
            weekend_session_ratio=("weekend_session", "mean"),
            night_session_ratio=("night_session", "mean"),
        )
        .reset_index()
    )
    features["sessions_per_active_day"] = features["session_count"] / features["active_days"]
    features = features.loc[:, ["user_id", *RAW_FEATURES]]

    labels, evaluations, best_k = select_user_clusters(features, seed=seed)
    clustered = features.copy()
    clustered["cluster"] = labels.astype("int32")
    profiles = clustered.groupby("cluster")[RAW_FEATURES].mean().reset_index()
    profiles.insert(
        1, "users", clustered["cluster"].value_counts().sort_index().to_numpy(dtype="int32")
    )
    best_silhouette = next(item["silhouette"] for item in evaluations if item["clusters"] == best_k)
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
    return clustered, profiles, report


# ---------------------------------------------------------------------------
# Movement anomalies
# ---------------------------------------------------------------------------


def haversine_km(
    previous_latitude: np.ndarray | pd.Series,
    previous_longitude: np.ndarray | pd.Series,
    latitude: np.ndarray | pd.Series,
    longitude: np.ndarray | pd.Series,
) -> np.ndarray:
    """Вычисляет расстояние в километрах между парами координат."""
    previous_latitude = np.asarray(previous_latitude, dtype="float64")
    previous_longitude = np.asarray(previous_longitude, dtype="float64")
    latitude = np.asarray(latitude, dtype="float64")
    longitude = np.asarray(longitude, dtype="float64")
    latitude_delta = np.radians(latitude - previous_latitude) / 2
    longitude_delta = np.radians(longitude - previous_longitude) / 2
    haversine = (
        np.sin(latitude_delta) ** 2
        + np.cos(np.radians(previous_latitude))
        * np.cos(np.radians(latitude))
        * np.sin(longitude_delta) ** 2
    )
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))


def movement_baseline(
    sessions: pd.DataFrame, max_speed_kmh: float = 1000.0, min_distance_km: float = 1.0
) -> tuple[pd.DataFrame, dict]:
    """Помечает физически неправдоподобные переходы как кандидатов, а не подтверждённые отказы."""
    columns = [
        "session_id",
        "user_id",
        "station_id",
        "latitude",
        "longitude",
        "start_time",
        "end_time",
        "split",
    ]
    sessions = sessions.loc[:, columns]
    ordered = sessions.loc[sessions["user_id"].notna() & sessions["station_id"].notna()].copy()
    ordered = ordered.sort_values(
        ["user_id", "start_time", "session_id"], kind="stable"
    ).reset_index(drop=True)
    by_user = ordered.groupby("user_id", sort=False, observed=True)
    ordered["previous_station_id"] = by_user["station_id"].shift()
    ordered["previous_latitude"] = by_user["latitude"].shift()
    ordered["previous_longitude"] = by_user["longitude"].shift()
    ordered["previous_end_time"] = by_user["end_time"].shift()

    transitions = ordered.loc[ordered["previous_station_id"].notna()].copy()
    transitions["gap_seconds"] = (
        transitions["start_time"] - transitions["previous_end_time"]
    ).dt.total_seconds()
    transitions["distance_km"] = haversine_km(
        transitions["previous_latitude"],
        transitions["previous_longitude"],
        transitions["latitude"],
        transitions["longitude"],
    )
    transitions["speed_kmh"] = (
        transitions["distance_km"] / (transitions["gap_seconds"] / 3600.0)
    ).where(transitions["gap_seconds"] > 0)
    transitions["is_anomaly"] = (
        (transitions["gap_seconds"] > 0)
        & (transitions["distance_km"] > min_distance_km)
        & (transitions["speed_kmh"] > max_speed_kmh)
    )

    in_scope = transitions.loc[transitions["split"].isin(["train", "validation", "test"])]
    anomalies = in_scope.loc[in_scope["is_anomaly"]].sort_values(
        ["speed_kmh", "session_id"], ascending=[False, True], kind="stable"
    )
    output_columns = [
        "session_id",
        "user_id",
        "split",
        "previous_station_id",
        "station_id",
        "previous_end_time",
        "start_time",
        "gap_seconds",
        "distance_km",
        "speed_kmh",
    ]
    summary = (
        in_scope.assign(
            evaluable_transitions=in_scope["gap_seconds"] > 0,
            non_positive_gaps=in_scope["gap_seconds"] <= 0,
        )
        .groupby("split", observed=True)
        .agg(
            transitions=("session_id", "size"),
            evaluable_transitions=("evaluable_transitions", "sum"),
            non_positive_gaps=("non_positive_gaps", "sum"),
            anomalies=("is_anomaly", "sum"),
        )
        .reset_index()
    )
    summary["anomaly_rate"] = summary["anomalies"] / summary["evaluable_transitions"]
    example_columns = [
        "session_id",
        "split",
        "previous_station_id",
        "station_id",
        "gap_seconds",
        "distance_km",
        "speed_kmh",
    ]
    examples = anomalies.loc[
        anomalies["split"].isin(["validation", "test"]), example_columns
    ].head(20)
    report = {
        "method": "transparent physical rule on consecutive valid user sessions",
        "max_speed_kmh": max_speed_kmh,
        "min_distance_km": min_distance_km,
        "speed_definition": "haversine distance / seconds between previous end and current start",
        "metrics": {
            row["split"]: {key: value for key, value in row.items() if key != "split"}
            for row in summary.to_dict(orient="records")
        },
        "validation_test_examples": examples.to_dict(orient="records"),
        "limitation": (
            "No ground-truth movement anomalies are available; review examples before use."
        ),
    }
    return anomalies.loc[:, output_columns], report


# ---------------------------------------------------------------------------
# Station inactivity
# ---------------------------------------------------------------------------


def inactivity_baseline(
    sessions: pd.DataFrame,
    quantile: float = 0.99,
    min_alert_gap_seconds: int = 3600,
    return_all_intervals: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Оценивает необычно длинные наблюдаемые интервалы по статистикам обучающей выборки."""
    sessions = sessions.loc[
        sessions["station_id"].notna(), ["session_id", "station_id", "start_time", "split"]
    ].copy()
    ordered = sessions.sort_values(
        ["station_id", "start_time", "session_id"], kind="stable"
    ).reset_index(drop=True)
    ordered["previous_start_time"] = ordered.groupby("station_id", sort=False)[
        "start_time"
    ].shift()
    gaps = ordered.loc[ordered["previous_start_time"].notna()].copy()
    gaps["gap_seconds"] = (
        gaps["start_time"] - gaps["previous_start_time"]
    ).dt.total_seconds()
    train = gaps.loc[(gaps["split"] == "train") & (gaps["gap_seconds"] > 0)]

    station_statistics = (
        train.groupby("station_id", observed=True)
        .agg(
            train_gaps=("gap_seconds", "size"),
            predicted_gap_seconds=("gap_seconds", "median"),
            train_gap_quantile_seconds=("gap_seconds", lambda values: values.quantile(quantile)),
        )
        .reset_index()
    )
    station_statistics["alert_threshold_seconds"] = station_statistics[
        "train_gap_quantile_seconds"
    ].clip(lower=min_alert_gap_seconds)
    global_median = float(train["gap_seconds"].median())
    global_quantile = float(train["gap_seconds"].quantile(quantile))
    global_threshold = max(global_quantile, min_alert_gap_seconds)

    scored = gaps.loc[
        gaps["split"].isin(["validation", "test"]) & (gaps["gap_seconds"] > 0)
    ].merge(
        station_statistics,
        on="station_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    scored["predicted_gap_seconds"] = scored["predicted_gap_seconds"].fillna(global_median)
    scored["alert_threshold_seconds"] = scored["alert_threshold_seconds"].fillna(global_threshold)
    scored["is_long_gap"] = scored["gap_seconds"] > scored["alert_threshold_seconds"]
    scored_columns = [
        "session_id",
        "station_id",
        "previous_start_time",
        "start_time",
        "split",
        "gap_seconds",
        "predicted_gap_seconds",
        "alert_threshold_seconds",
        "is_long_gap",
    ]
    scored = scored.loc[:, scored_columns]
    alerts = scored.loc[scored["is_long_gap"]].sort_values(
        ["gap_seconds", "session_id"], ascending=[False, True], kind="stable"
    )

    metrics = {}
    for split, group in scored.groupby("split", sort=True, observed=True):
        errors = group["gap_seconds"] - group["predicted_gap_seconds"]
        long_gaps = int(group["is_long_gap"].sum())
        metrics[split] = {
            "gaps": len(group),
            "mae": float(errors.abs().mean()),
            "rmse": float(np.sqrt(np.square(errors).mean())),
            "long_gaps": long_gaps,
            "long_gap_rate": long_gaps / len(group),
        }
    example_columns = [
        "session_id",
        "station_id",
        "split",
        "previous_start_time",
        "start_time",
        "gap_seconds",
        "predicted_gap_seconds",
        "alert_threshold_seconds",
    ]
    report = {
        "method": "train station median inter-arrival gap and station-specific quantile alert",
        "station_gap_quantile": quantile,
        "min_alert_gap_seconds": min_alert_gap_seconds,
        "global_train_median_gap_seconds": global_median,
        "global_train_quantile_seconds": global_quantile,
        "metrics": metrics,
        "longest_validation_test_gaps": alerts.loc[:, example_columns].head(20).to_dict(
            orient="records"
        ),
        "limitation": (
            "Inter-arrival gaps measure observed station inactivity, "
            "not confirmed equipment downtime."
        ),
    }
    if return_all_intervals:
        report["station_statistics"] = station_statistics.to_dict(orient="records")
        report["global_alert_threshold_seconds"] = global_threshold
        return scored.reset_index(drop=True), report
    return alerts, report

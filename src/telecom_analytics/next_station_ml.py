"""Экспериментальный ранкер кандидатов для реальной смены станции.

Вместо multiclass на все станции формируется небольшой train-набор кандидатов, а CatBoostClassifier
оценивает пары «контекст пользователя → кандидатская станция». Обучение идёт только на реальных
сменах, но оценка намеренно проводится на всех validation-переходах: отдельного классификатора
вероятности смены нет. Этот эксперимент не вошёл в финальный состав моделей согласно ADR-0004.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from telecom_analytics.baselines import (
    build_candidate_map,
    haversine_km,
    next_station_baseline,
    prediction_matrix,
)
from telecom_analytics.metrics import ranking_metrics

NEXT_STATION_FEATURES = [
    "current_station_id",
    "previous_station_id",
    "previous_previous_station_id",
    "user_session_number",
    "user_previous_changes",
    "user_previous_transitions",
    "user_previous_change_ratio",
    "gap_seconds",
    "candidate_station_id",
    "candidate_train_popularity",
    "current_candidate_transition_count",
    "candidate_distance_km",
    "candidate_direction_degrees",
]
CATEGORICAL_FEATURES = [
    "current_station_id",
    "previous_station_id",
    "previous_previous_station_id",
    "candidate_station_id",
]
CONTEXT_FEATURES = [
    column
    for column in NEXT_STATION_FEATURES
    if column
    not in {
        "candidate_station_id",
        "candidate_train_popularity",
        "current_candidate_transition_count",
        "candidate_distance_km",
        "candidate_direction_degrees",
    }
]
NUMERIC_FEATURES = [
    column for column in NEXT_STATION_FEATURES if column not in CATEGORICAL_FEATURES
]
EVALUATION_BATCH_ROWS = 25_000


def _next_station_targets(sessions: pd.DataFrame) -> pd.DataFrame:
    """Создаёт контексты и таргет следующей станции без перехода между split.

    Предыдущие станции, число прошлых смен и gap вычисляются по истории до текущей сессии. Следующая
    станция сдвигается вверх внутри пользователя и сохраняется только при совпадении текущего и
    следующего split. ``is_real_change`` отличает смену станции от повторной сессии на той же.
    """
    columns = ["session_id", "user_id", "station_id", "split", "start_time", "end_time"]
    ordered = sessions.loc[
        sessions["split"].isin(["train", "validation"])
        & sessions["station_id"].notna()
        & sessions["user_id"].notna(),
        columns,
    ].copy()
    ordered = ordered.sort_values(
        ["user_id", "start_time", "session_id"], kind="stable"
    ).reset_index(drop=True)
    by_user = ordered.groupby("user_id", sort=False, observed=True)
    ordered["user_session_number"] = by_user.cumcount() + 1
    ordered["previous_station_id"] = by_user["station_id"].shift()
    ordered["previous_previous_station_id"] = by_user["station_id"].shift(2)
    previous_end_time = by_user["end_time"].shift()
    gap_seconds = (ordered["start_time"] - previous_end_time).dt.total_seconds()
    ordered["gap_seconds"] = gap_seconds.where(gap_seconds >= 0)
    change_to_current = (
        ordered["previous_station_id"].notna()
        & ordered["station_id"].ne(ordered["previous_station_id"])
    ).astype("int32")
    ordered["user_previous_changes"] = (
        change_to_current.groupby(ordered["user_id"], sort=False, observed=True).cumsum()
        - change_to_current
    )
    ordered["user_previous_transitions"] = (
        (ordered["user_session_number"] - 2).clip(lower=0)
    )
    ordered["user_previous_change_ratio"] = ordered["user_previous_changes"] / ordered[
        "user_previous_transitions"
    ].replace(0, np.nan)
    ordered["next_station_id"] = by_user["station_id"].shift(-1)
    ordered["next_split"] = by_user["split"].shift(-1)
    targets = ordered.loc[
        ordered["next_station_id"].notna()
        & (ordered["split"] == ordered["next_split"])
        & ordered["split"].isin(["train", "validation"])
    ].copy()
    targets = targets.rename(columns={"station_id": "current_station_id"})
    targets["current_station_id"] = targets["current_station_id"].astype("int32")
    targets["next_station_id"] = targets["next_station_id"].astype("int32")
    targets["is_real_change"] = targets["current_station_id"] != targets["next_station_id"]
    return targets.sort_values("session_id", kind="stable").reset_index(drop=True)


def _candidate_matrix(
    contexts: pd.DataFrame,
    candidate_map: dict[int, list[int]],
    global_candidates: list[int],
    candidate_k: int,
) -> np.ndarray:
    return prediction_matrix(
        contexts["current_station_id"].to_numpy(dtype="int32"),
        candidate_map,
        global_candidates,
        candidate_k,
    )


def _make_candidate_statistics(
    transitions: pd.DataFrame, stations: pd.DataFrame, station_count: int
) -> dict[str, np.ndarray]:
    popularity = np.zeros(station_count, dtype="float32")
    global_popularity = transitions.groupby("next_station_id", observed=True)[
        "transition_count"
    ].sum()
    popularity[global_popularity.index.to_numpy(dtype="int32")] = (
        global_popularity.to_numpy(dtype="float32")
    )

    transition_keys = (
        transitions["current_station_id"].to_numpy(dtype="int64") * station_count
        + transitions["next_station_id"].to_numpy(dtype="int64")
    )
    order = np.argsort(transition_keys, kind="stable")
    station_rows = stations.drop_duplicates("station_id")
    station_ids = station_rows["station_id"].to_numpy(dtype="int32")
    latitudes = np.full(station_count, np.nan, dtype="float64")
    longitudes = np.full(station_count, np.nan, dtype="float64")
    latitudes[station_ids] = station_rows["station_latitude"].to_numpy(dtype="float64")
    longitudes[station_ids] = station_rows["station_longitude"].to_numpy(dtype="float64")
    return {
        "station_count": np.asarray(station_count),
        "popularity": popularity,
        "transition_keys": transition_keys[order],
        "transition_counts": transitions["transition_count"].to_numpy(dtype="float32")[
            order
        ],
        "latitudes": latitudes,
        "longitudes": longitudes,
    }


def _add_candidate_features(
    pairs: pd.DataFrame, statistics: dict[str, np.ndarray]
) -> pd.DataFrame:
    current = pairs["current_station_id"].to_numpy(dtype="int32")
    candidate = pairs["candidate_station_id"].to_numpy(dtype="int32")
    station_count = int(statistics["station_count"])
    pairs["candidate_train_popularity"] = statistics["popularity"][candidate]

    pair_keys = current.astype("int64") * station_count + candidate
    transition_keys = statistics["transition_keys"]
    positions = np.searchsorted(transition_keys, pair_keys)
    found = positions < len(transition_keys)
    found[found] &= transition_keys[positions[found]] == pair_keys[found]
    transition_counts = np.zeros(len(pairs), dtype="float32")
    transition_counts[found] = statistics["transition_counts"][positions[found]]
    pairs["current_candidate_transition_count"] = transition_counts

    previous_latitude = statistics["latitudes"][current]
    previous_longitude = statistics["longitudes"][current]
    latitude = statistics["latitudes"][candidate]
    longitude = statistics["longitudes"][candidate]
    distance = haversine_km(
        previous_latitude, previous_longitude, latitude, longitude
    )
    pairs["candidate_distance_km"] = distance.astype("float32")

    lat1 = np.radians(previous_latitude)
    lat2 = np.radians(latitude)
    delta_longitude = np.radians(longitude - previous_longitude)
    x = np.sin(delta_longitude) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(
        delta_longitude
    )
    direction = (np.degrees(np.arctan2(x, y)) + 360) % 360
    direction[distance == 0] = np.nan
    pairs["candidate_direction_degrees"] = direction.astype("float32")
    return pairs


def _model_features(features: pd.DataFrame) -> pd.DataFrame:
    matrix = features.loc[:, NEXT_STATION_FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        matrix[column] = pd.to_numeric(matrix[column], errors="coerce").fillna(-1).astype(
            "int32"
        )
    for column in NUMERIC_FEATURES:
        matrix[column] = pd.to_numeric(matrix[column], errors="coerce").astype("float32")
    return matrix


def _candidate_pairs(
    contexts: pd.DataFrame,
    candidates: np.ndarray,
    statistics: dict[str, np.ndarray],
    *,
    include_target: bool = False,
) -> pd.DataFrame:
    context_rows = np.repeat(np.arange(len(contexts), dtype="int32"), candidates.shape[1])
    flat_candidates = candidates.ravel()
    valid = flat_candidates >= 0
    columns = CONTEXT_FEATURES + (["next_station_id"] if include_target else [])
    pairs = contexts.loc[:, columns].iloc[context_rows[valid]].reset_index(drop=True)
    pairs["candidate_station_id"] = flat_candidates[valid]
    return _add_candidate_features(pairs, statistics)


def _ranking_report(
    target: np.ndarray, matrices: dict[str, np.ndarray]
) -> dict[str, dict]:
    reports = {}
    for method, matrix in matrices.items():
        if len(target) == 0:
            reports[method] = {
                "rows": 0,
                "top_1_accuracy": None,
                f"top_{matrix.shape[1]}_accuracy": None,
                "mrr": None,
            }
        else:
            reports[method] = ranking_metrics(target, matrix)
    return reports


def _fit_change_ranker(
    targets: pd.DataFrame,
    candidate_map: dict[int, list[int]],
    global_candidates: list[int],
    candidate_k: int,
    statistics: dict[str, np.ndarray],
    seed: int,
    iterations: int,
) -> CatBoostClassifier:
    """Обучает бинарный Logloss-скорер на кандидатских парах реальных train-смен.

    Правильный кандидат получает метку 1, остальные - 0. Если фактическая следующая станция не вошла
    в кандидатский список, все пары контекста отрицательны: модель не может исправить ошибку
    кандидатского покрытия. Статистики популярности и переходов уже построены только на train.
    """
    changes = targets.loc[(targets["split"] == "train") & targets["is_real_change"]]
    if changes.empty:
        raise ValueError("Next-station ML experiment requires real changes in train data")
    candidates = _candidate_matrix(changes, candidate_map, global_candidates, candidate_k)
    pairs = _candidate_pairs(changes, candidates, statistics, include_target=True)
    labels = (
        pairs["candidate_station_id"].to_numpy(dtype="int32")
        == pairs["next_station_id"].to_numpy(dtype="int32")
    ).astype("int8")
    model = CatBoostClassifier(
        iterations=iterations,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(
        _model_features(pairs),
        labels,
        cat_features=CATEGORICAL_FEATURES,
    )
    return model


def _rank_candidates(
    contexts: pd.DataFrame,
    candidate_map: dict[int, list[int]],
    global_candidates: list[int],
    candidate_k: int,
    top_k: int,
    statistics: dict[str, np.ndarray],
    model: CatBoostClassifier,
) -> tuple[np.ndarray, np.ndarray]:
    """Сортирует кандидатов по predict_proba и возвращает Top-K вместе с Top-1 score.

    Оценка разбивается на batches, чтобы не материализовать сразу все контекст-кандидатные пары.
    При равенстве вероятностей используется меньший ``station_id``; пустые позиции остаются ``-1``.
    """
    ranked_candidates = np.full((len(contexts), top_k), -1, dtype="int32")
    top1_scores = np.full(len(contexts), -np.inf, dtype="float64")
    for start in range(0, len(contexts), EVALUATION_BATCH_ROWS):
        end = min(start + EVALUATION_BATCH_ROWS, len(contexts))
        batch = contexts.iloc[start:end]
        candidates = _candidate_matrix(batch, candidate_map, global_candidates, candidate_k)
        pairs = _candidate_pairs(batch, candidates, statistics)
        scores = np.full(candidates.shape, -np.inf, dtype="float64")
        valid = candidates.ravel() >= 0
        scores.ravel()[valid] = model.predict_proba(_model_features(pairs))[:, 1]
        tie_break = np.where(candidates >= 0, candidates, np.iinfo(np.int32).max)
        order = np.lexsort((tie_break, -scores), axis=1)[:, :top_k]
        ranked_candidates[start:end] = np.take_along_axis(candidates, order, axis=1)
        ranked_scores = np.take_along_axis(scores, order, axis=1)
        top1_scores[start:end] = ranked_scores[:, 0]
    return ranked_candidates, top1_scores


def next_station_change_ml_experiment(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    seed: int = 42,
    iterations: int = 100,
    candidate_k: int = 10,
    top_k: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """Обучает change ranker и сравнивает его с transition/persistence на validation.

    Кандидаты строятся только из train transition Top-``candidate_k`` с глобальным popularity
    fallback. В признаки входят предыдущие станции, прошлая частота смен, gap, популярность и
    частота перехода кандидата, расстояние и направление. Координаты берутся из справочника станций.
    ``user_id`` определяет историю и cold-start срез, но не подаётся модели.

    Модель обучена только на реальных сменах, однако применяется ко всем validation-контекстам без
    предварительного решения «будет ли смена». Поэтому report разделяет общие Top-1/Top-5/MRR и
    условные метрики реальных смен. Это различие необходимо для понимания причины отклонения модели.

    Args:
        sessions: Train/validation-сессии; test не участвует в эксперименте.
        stations: Координаты для географических признаков кандидатов.
        seed: Random seed CatBoost.
        iterations: Число деревьев классификатора.
        candidate_k: Число кандидатов до ранжирования, по умолчанию 10.
        top_k: Число возвращаемых позиций, по умолчанию 5.

    Returns:
        Пару ``(predictions, report)``. Predictions дополнительно содержит baseline-кандидатов,
        cold-флаги и диагностику Top-1 CatBoost. Report включает общие, real-change и cold/warm
        метрики. Значения ``-1`` в матрице означают нехватку кандидатов.

    Raises:
        ValueError: Если ``top_k`` вне ``1..candidate_k`` или в train нет реальных смен.
    """
    if not 1 <= top_k <= candidate_k:
        raise ValueError("top_k must be between 1 and candidate_k")
    scoped = sessions.loc[
        sessions["split"].isin(["train", "validation"]),
        ["session_id", "user_id", "station_id", "split", "start_time", "end_time"],
    ].copy()
    targets = _next_station_targets(scoped)
    train_targets = targets.loc[targets["split"] == "train"]
    transitions = (
        train_targets.groupby(["current_station_id", "next_station_id"], observed=True)
        .size()
        .rename("transition_count")
        .reset_index()
    )
    candidate_map, global_candidates = build_candidate_map(transitions, candidate_k)
    station_count = max(
        int(targets["current_station_id"].max()),
        int(targets["next_station_id"].max()),
        int(stations["station_id"].max()),
    ) + 1
    statistics = _make_candidate_statistics(transitions, stations, station_count)
    model = _fit_change_ranker(
        targets, candidate_map, global_candidates, candidate_k, statistics, seed, iterations
    )

    evaluation = targets.loc[targets["split"] == "validation"].copy()
    ml_matrix, ml_top1_scores = _rank_candidates(
        evaluation,
        candidate_map,
        global_candidates,
        candidate_k,
        top_k,
        statistics,
        model,
    )
    baseline_predictions, baseline_report = next_station_baseline(scoped, top_k=top_k)
    baseline_predictions = baseline_predictions.loc[
        baseline_predictions["split"] == "validation"
    ].rename(
        columns={
            f"predicted_station_{rank}": f"transition_station_{rank}"
            for rank in range(1, top_k + 1)
        }
    )
    predictions = evaluation.merge(
        baseline_predictions.drop(columns=["split", "next_station_id"]),
        on="session_id",
        how="inner",
        validate="one_to_one",
        sort=False,
    )
    train_sessions = scoped.loc[
        (scoped["split"] == "train")
        & scoped["station_id"].notna()
        & scoped["user_id"].notna()
    ]
    predictions["is_cold_user"] = ~predictions["user_id"].isin(
        train_sessions["user_id"].unique()
    )
    predictions["is_cold_station"] = ~predictions["current_station_id"].isin(
        train_sessions["station_id"].unique()
    )
    transition_matrix = predictions.loc[
        :, [f"transition_station_{rank}" for rank in range(1, top_k + 1)]
    ].to_numpy(dtype="int32")
    baseline_global_candidates = baseline_report["global_candidates"]
    persistence_map = {
        int(station_id): [int(station_id)]
        + [value for value in baseline_global_candidates if value != int(station_id)]
        for station_id in predictions["current_station_id"].unique()
    }
    persistence_matrix = prediction_matrix(
        predictions["current_station_id"].to_numpy(dtype="int32"),
        persistence_map,
        baseline_global_candidates,
        top_k,
    )
    for rank in range(top_k):
        predictions[f"catboost_station_{rank + 1}"] = ml_matrix[:, rank]
    predictions["catboost_top_1_score"] = ml_top1_scores
    top1_features = _add_candidate_features(
        predictions.loc[:, ["current_station_id"]].assign(
            candidate_station_id=ml_matrix[:, 0]
        ),
        statistics,
    )
    predictions["catboost_top_1_train_popularity"] = top1_features[
        "candidate_train_popularity"
    ].to_numpy()
    predictions["catboost_top_1_transition_count"] = top1_features[
        "current_candidate_transition_count"
    ].to_numpy()
    predictions["catboost_top_1_distance_km"] = top1_features[
        "candidate_distance_km"
    ].to_numpy()
    predictions["catboost_top_1_direction_degrees"] = top1_features[
        "candidate_direction_degrees"
    ].to_numpy()
    predictions = predictions.sort_values("session_id", kind="stable").reset_index(drop=True)

    target = predictions["next_station_id"].to_numpy(dtype="int32")
    matrices = {
        "station_transition": transition_matrix,
        "persistence": persistence_matrix,
        "catboost_change_ranker": ml_matrix,
    }
    metrics = _ranking_report(target, matrices)
    change_mask = predictions["is_real_change"].to_numpy()
    change_metrics = _ranking_report(
        target[change_mask], {name: matrix[change_mask] for name, matrix in matrices.items()}
    )
    cold_masks = {
        "cold_users": predictions["is_cold_user"].to_numpy(),
        "warm_users": ~predictions["is_cold_user"].to_numpy(),
        "cold_stations": predictions["is_cold_station"].to_numpy(),
        "warm_stations": ~predictions["is_cold_station"].to_numpy(),
    }
    cold_metrics = {
        group: _ranking_report(
            target[mask], {name: matrix[mask] for name, matrix in matrices.items()}
        )
        for group, mask in cold_masks.items()
    }
    report = {
        "method": "binary CatBoost candidate ranker trained only on real station changes",
        "target": "next station for real station changes only",
        "seed": seed,
        "iterations": iterations,
        "depth": 6,
        "learning_rate": 0.05,
        "loss_function": "Logloss",
        "candidate_k": candidate_k,
        "top_k": top_k,
        "global_candidates": global_candidates,
        "train_change_contexts": int(
            ((targets["split"] == "train") & targets["is_real_change"]).sum()
        ),
        "feature_names": NEXT_STATION_FEATURES.copy(),
        "categorical_features": CATEGORICAL_FEATURES.copy(),
        "metrics": {"validation": metrics},
        "metrics_by_target": {"real_changes": change_metrics},
        "metrics_by_cold_start": cold_metrics,
    }
    return predictions, report

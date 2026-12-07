"""Сравниваем прогноз следующей станции по частотам переходов и по двум моделям CatBoost."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from telecom_baseline.baselines import (
    build_candidate_map,
    haversine_km,
    next_station_baseline,
    prediction_matrix,
)
from telecom_baseline.metrics import ranking_metrics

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
GATE_CATEGORICAL_FEATURES = [
    "current_station_id",
    "previous_station_id",
    "previous_previous_station_id",
]
EVALUATION_BATCH_ROWS = 25_000


def _next_station_targets(sessions: pd.DataFrame) -> pd.DataFrame:
    """Строим пары внутри одного периода. Историю пользователя берём до прогноза."""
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


@dataclass
class _NextStationData:
    """Внутреннее состояние conditional ranker и stay/change gate одного эксперимента."""

    scoped: pd.DataFrame
    targets: pd.DataFrame
    candidate_k: int
    candidate_map: dict[int, list[int]]
    global_candidates: list[int]
    statistics: dict[str, np.ndarray]

    @property
    def train_targets(self) -> pd.DataFrame:
        return self.targets.loc[self.targets["split"] == "train"]


def _prepare_experiment(
    sessions: pd.DataFrame, stations: pd.DataFrame, candidate_k: int
) -> _NextStationData:
    """Строит таргеты и кандидатов один раз на всём доступном train без November."""
    scoped = sessions.loc[
        sessions["split"].isin(["train", "validation"]),
        ["session_id", "user_id", "station_id", "split", "start_time", "end_time"],
    ].copy()
    targets = _next_station_targets(scoped)
    transitions = (
        targets.loc[targets["split"] == "train"]
        .groupby(["current_station_id", "next_station_id"], observed=True)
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
    return _NextStationData(
        scoped=scoped,
        targets=targets,
        candidate_k=candidate_k,
        candidate_map=candidate_map,
        global_candidates=global_candidates,
        statistics=statistics,
    )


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


def _model_features(
    features: pd.DataFrame,
    feature_names: list[str] = NEXT_STATION_FEATURES,
    categorical_features: list[str] = CATEGORICAL_FEATURES,
) -> pd.DataFrame:
    """Приводит выбранный набор признаков к типам CatBoost."""
    matrix = features.loc[:, feature_names].copy()
    numeric_features = [column for column in feature_names if column not in categorical_features]
    for column in categorical_features:
        matrix[column] = pd.to_numeric(matrix[column], errors="coerce").fillna(-1).astype(
            "int32"
        )
    for column in numeric_features:
        matrix[column] = pd.to_numeric(matrix[column], errors="coerce").astype("float32")
    return matrix


def _fit_change_gate(
    targets: pd.DataFrame, seed: int, iterations: int
) -> CatBoostClassifier | float:
    train = targets.loc[targets["split"] == "train"]
    labels = train["is_real_change"].astype("int8")
    if labels.nunique() < 2:
        return float(labels.iloc[0])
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
        _model_features(train, CONTEXT_FEATURES, GATE_CATEGORICAL_FEATURES),
        labels,
        cat_features=GATE_CATEGORICAL_FEATURES,
    )
    return model


def _change_probabilities(
    model: CatBoostClassifier | float, contexts: pd.DataFrame
) -> np.ndarray:
    if isinstance(model, float):
        return np.full(len(contexts), model, dtype="float64")
    probabilities = np.empty(len(contexts), dtype="float64")
    for start in range(0, len(contexts), EVALUATION_BATCH_ROWS):
        end = min(start + EVALUATION_BATCH_ROWS, len(contexts))
        probabilities[start:end] = model.predict_proba(
            _model_features(
                contexts.iloc[start:end], CONTEXT_FEATURES, GATE_CATEGORICAL_FEATURES
            )
        )[:, 1]
    return probabilities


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


def _baseline_comparison(
    data: _NextStationData, evaluation: pd.DataFrame, top_k: int
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Собирает строки оценки, cold-флаги и baseline-матрицы общего эксперимента."""
    baseline_predictions, baseline_report = next_station_baseline(data.scoped, top_k=top_k)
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
    train_sessions = data.scoped.loc[
        (data.scoped["split"] == "train")
        & data.scoped["station_id"].notna()
        & data.scoped["user_id"].notna()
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
    global_candidates = baseline_report["global_candidates"]
    persistence_map = {
        int(station_id): [int(station_id)]
        + [value for value in global_candidates if value != int(station_id)]
        for station_id in predictions["current_station_id"].unique()
    }
    persistence_matrix = prediction_matrix(
        predictions["current_station_id"].to_numpy(dtype="int32"),
        persistence_map,
        global_candidates,
        top_k,
    )
    return predictions, {
        "station_transition": transition_matrix,
        "persistence": persistence_matrix,
    }


def _metric_sections(
    predictions: pd.DataFrame, matrices: dict[str, np.ndarray]
) -> dict[str, dict]:
    """Вычисляет общие, real-change и cold/warm срезы на одних predictions."""
    target = predictions["next_station_id"].to_numpy(dtype="int32")
    actual_change = predictions["is_real_change"].to_numpy(dtype=bool)
    cold_masks = {
        "cold_users": predictions["is_cold_user"].to_numpy(),
        "warm_users": ~predictions["is_cold_user"].to_numpy(),
        "cold_stations": predictions["is_cold_station"].to_numpy(),
        "warm_stations": ~predictions["is_cold_station"].to_numpy(),
    }
    return {
        "metrics": {"validation": _ranking_report(target, matrices)},
        "metrics_by_target": {
            "real_changes": _ranking_report(
                target[actual_change],
                {name: matrix[actual_change] for name, matrix in matrices.items()},
            )
        },
        "metrics_by_cold_start": {
            group: _ranking_report(
                target[mask], {name: matrix[mask] for name, matrix in matrices.items()}
            )
            for group, mask in cold_masks.items()
        },
    }


def _fit_change_ranker(
    targets: pd.DataFrame,
    candidate_map: dict[int, list[int]],
    global_candidates: list[int],
    candidate_k: int,
    statistics: dict[str, np.ndarray],
    seed: int,
    iterations: int,
) -> CatBoostClassifier:
    """Обучаем ранкер на переходах со сменой станции. Ответом служит совпадение с кандидатом."""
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
    """Оцениваем кандидатов частями. При равном прогнозе выбираем станцию по номеру."""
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


def next_station_two_stage_ml_experiment(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    seed: int = 42,
    iterations: int = 100,
    candidate_k: int = 10,
    top_k: int = 5,
    change_threshold: float = 0.5,
) -> tuple[pd.DataFrame, dict]:
    """Сначала оцениваем вероятность смены, затем ранжируем кандидатов для первых K мест."""
    if not 1 <= top_k <= candidate_k:
        raise ValueError("top_k must be between 1 and candidate_k")
    if not 0 <= change_threshold <= 1:
        raise ValueError("change_threshold must be between 0 and 1")
    data = _prepare_experiment(sessions, stations, candidate_k)
    ranker = _fit_change_ranker(
        data.targets,
        data.candidate_map,
        data.global_candidates,
        data.candidate_k,
        data.statistics,
        seed,
        iterations,
    )
    gate = _fit_change_gate(data.targets, seed, iterations)

    evaluation = data.targets.loc[data.targets["split"] == "validation"].copy()
    ranked_candidates, _ = _rank_candidates(
        evaluation,
        data.candidate_map,
        data.global_candidates,
        data.candidate_k,
        data.candidate_k,
        data.statistics,
        ranker,
    )
    current = evaluation["current_station_id"].to_numpy(dtype="int32")
    valid_alternative = (ranked_candidates >= 0) & (ranked_candidates != current[:, None])
    alternative_order = np.argsort(~valid_alternative, axis=1, kind="stable")
    all_alternatives = np.take_along_axis(ranked_candidates, alternative_order, axis=1).copy()
    sorted_valid = np.take_along_axis(valid_alternative, alternative_order, axis=1)
    all_alternatives[~sorted_valid] = -1
    alternatives = all_alternatives[:, :top_k].copy()
    stay_matrix = np.concatenate(
        [current[:, None], alternatives[:, : top_k - 1]], axis=1
    ).astype("int32")
    change_probability = _change_probabilities(gate, evaluation)
    predicted_change = change_probability >= change_threshold
    two_stage_matrix = np.where(
        predicted_change[:, None], alternatives, stay_matrix
    ).astype("int32")

    predictions, baseline_matrices = _baseline_comparison(data, evaluation, top_k)
    predictions["change_probability"] = change_probability
    predictions["predicted_change"] = predicted_change
    ranker_matrix = ranked_candidates[:, :top_k]
    for rank in range(top_k):
        predictions[f"catboost_station_{rank + 1}"] = ranker_matrix[:, rank]
        predictions[f"two_stage_station_{rank + 1}"] = two_stage_matrix[:, rank]
    predictions = predictions.sort_values("session_id", kind="stable").reset_index(drop=True)

    target = predictions["next_station_id"].to_numpy(dtype="int32")
    actual_change = predictions["is_real_change"].to_numpy(dtype=bool)
    matrices = {
        **baseline_matrices,
        "catboost_change_ranker": ranker_matrix,
        "catboost_two_stage": two_stage_matrix,
    }
    false_change = predicted_change & ~actual_change
    false_stay = ~predicted_change & actual_change
    threshold_diagnostics = []
    for threshold in np.linspace(0.0, 1.0, 11):
        threshold_change = change_probability >= threshold
        threshold_matrix = np.where(
            threshold_change[:, None], alternatives, stay_matrix
        ).astype("int32")
        threshold_diagnostics.append(
            {
                "threshold": float(threshold),
                "predicted_change_rate": float(threshold_change.mean()),
                "overall": ranking_metrics(target, threshold_matrix),
                "real_changes": (
                    ranking_metrics(target[actual_change], threshold_matrix[actual_change])
                    if actual_change.any()
                    else None
                ),
            }
        )
    candidate_hit = all_alternatives == target[:, None]
    candidate_coverage = {
        "overall": (
            float((candidate_hit.any(axis=1) | (target == current)).mean())
            if len(target)
            else None
        ),
        "real_changes": (
            float(candidate_hit[actual_change].any(axis=1).mean())
            if actual_change.any()
            else None
        ),
    }
    report = {
        "method": "fixed-threshold stay/change gate with conditional candidate ranker",
        "target": "next station for all transitions",
        "seed": seed,
        "iterations": iterations,
        "depth": 6,
        "learning_rate": 0.05,
        "candidate_k": candidate_k,
        "top_k": top_k,
        "global_candidates": data.global_candidates,
        "train_rows": int(len(data.train_targets)),
        "train_transition_contexts": int(len(data.train_targets)),
        "train_change_contexts": int(data.train_targets["is_real_change"].sum()),
        "gate_feature_names": CONTEXT_FEATURES.copy(),
        "ranker_feature_names": NEXT_STATION_FEATURES.copy(),
        "gate": {
            "threshold": float(change_threshold),
            "predicted_change_rate": float(predicted_change.mean()) if len(target) else None,
            "actual_change_rate": float(actual_change.mean()) if len(target) else None,
            "accuracy": float((predicted_change == actual_change).mean()) if len(target) else None,
            "roc_auc": (
                float(roc_auc_score(actual_change, change_probability))
                if len(np.unique(actual_change)) == 2
                else None
            ),
            "pr_auc": (
                float(average_precision_score(actual_change, change_probability))
                if actual_change.any()
                else None
            ),
            "false_change": int(false_change.sum()),
            "false_stay": int(false_stay.sum()),
        },
        "candidate_coverage": candidate_coverage,
        "threshold_diagnostics": threshold_diagnostics,
        "november_test_used": False,
    }
    report.update(_metric_sections(predictions, matrices))
    return predictions, report


def next_station_change_ml_experiment(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    seed: int = 42,
    iterations: int = 100,
    candidate_k: int = 10,
    top_k: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """Ранжирует train-кандидатов бинарным скорером, обученным на реальных сменах."""
    if not 1 <= top_k <= candidate_k:
        raise ValueError("top_k must be between 1 and candidate_k")
    data = _prepare_experiment(sessions, stations, candidate_k)
    model = _fit_change_ranker(
        data.targets, data.candidate_map, data.global_candidates,
        candidate_k, data.statistics, seed, iterations,
    )
    evaluation = data.targets.loc[data.targets["split"] == "validation"].copy()
    ml_matrix, ml_top1_scores = _rank_candidates(
        evaluation, data.candidate_map, data.global_candidates,
        candidate_k, top_k, data.statistics, model,
    )
    predictions, matrices = _baseline_comparison(data, evaluation, top_k)
    for rank in range(top_k):
        predictions[f"catboost_station_{rank + 1}"] = ml_matrix[:, rank]
    predictions["catboost_top_1_score"] = ml_top1_scores
    top1_features = _add_candidate_features(
        predictions.loc[:, ["current_station_id"]].assign(
            candidate_station_id=ml_matrix[:, 0]
        ),
        data.statistics,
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

    matrices["catboost_change_ranker"] = ml_matrix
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
        "global_candidates": data.global_candidates,
        "train_change_contexts": int(
            data.train_targets["is_real_change"].sum()
        ),
        "feature_names": NEXT_STATION_FEATURES.copy(),
        "categorical_features": CATEGORICAL_FEATURES.copy(),
        **_metric_sections(predictions, matrices),
    }
    return predictions, report

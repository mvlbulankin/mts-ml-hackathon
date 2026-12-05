"""Проверка временной устойчивости пользовательских кластеров KMeans.

Модель независимо обучается на августе, сентябре и октябре. Совпадение индивидуальных разбиений
оценивается Adjusted Rand Index на общих пользователях, а произвольные номера меток сопоставляются
через сходство профилей. November в эту диагностику не входит.
"""

from __future__ import annotations

import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

from telecom_analytics.baselines import RAW_FEATURES, model_matrix, user_clustering

MONTH_WINDOWS = {
    "august": ("2014-08-01", "2014-09-01"),
    "september": ("2014-09-01", "2014-10-01"),
    "october": ("2014-10-01", "2014-11-01"),
}
COMPARISON_WINDOWS = [("august", "september"), ("september", "october")]


def _month_sessions(sessions: pd.DataFrame, month: str) -> pd.DataFrame:
    start, end = MONTH_WINDOWS[month]
    scoped = sessions.loc[
        (sessions["start_time"] >= pd.Timestamp(start))
        & (sessions["start_time"] < pd.Timestamp(end))
    ].copy()
    scoped["split"] = "train"
    return scoped


def _common_user_metrics(
    left: pd.DataFrame, right: pd.DataFrame
) -> dict[str, float | int | None]:
    common = left.loc[:, ["user_id", "cluster"]].merge(
        right.loc[:, ["user_id", "cluster"]],
        on="user_id",
        how="inner",
        suffixes=("_left", "_right"),
        validate="one_to_one",
        sort=False,
    )
    left_users = set(left["user_id"])
    right_users = set(right["user_id"])
    return {
        "common_users": len(common),
        "left_only_users": len(left_users - right_users),
        "right_only_users": len(right_users - left_users),
        "ari": (
            float(adjusted_rand_score(common["cluster_left"], common["cluster_right"]))
            if len(common) >= 2
            else None
        ),
    }


def _profile_dict(profile: pd.Series) -> dict[str, float]:
    return {feature: float(profile[feature]) for feature in RAW_FEATURES}


def _profile_metrics(
    left_clustered: pd.DataFrame,
    left_profiles: pd.DataFrame,
    right_clustered: pd.DataFrame,
    right_profiles: pd.DataFrame,
) -> dict:
    """Сопоставляет кластеры двух месяцев по расстоянию между профилями.

    StandardScaler обучается на объединённых месячных пользователях после log-преобразования
    исходных признаков. Евклидовы расстояния между средними профилями передаются венгерскому
    алгоритму, который находит взаимно однозначное соответствие без доверия к номерам меток.
    """
    combined_users = pd.concat([left_clustered, right_clustered], ignore_index=True)
    scaler = StandardScaler().fit(model_matrix(combined_users))
    combined_profiles = pd.concat([left_profiles, right_profiles], ignore_index=True)
    transformed = scaler.transform(model_matrix(combined_profiles))
    left_transformed = transformed[: len(left_profiles)]
    right_transformed = transformed[len(left_profiles) :]
    distances = euclidean_distances(left_transformed, right_transformed)
    left_indices, right_indices = linear_sum_assignment(distances)

    matches = []
    for left_index, right_index in zip(left_indices, right_indices, strict=True):
        left = left_profiles.iloc[left_index]
        right = right_profiles.iloc[right_index]
        matches.append(
            {
                "left_cluster": int(left["cluster"]),
                "right_cluster": int(right["cluster"]),
                "profile_distance": float(distances[left_index, right_index]),
                "left_users": int(left["users"]),
                "right_users": int(right["users"]),
                "left_profile": _profile_dict(left),
                "right_profile": _profile_dict(right),
            }
        )
    matched_left = {int(left_profiles.iloc[index]["cluster"]) for index in left_indices}
    matched_right = {int(right_profiles.iloc[index]["cluster"]) for index in right_indices}
    return {
        "profile_matches": matches,
        "unmatched_left_clusters": sorted(
            set(left_profiles["cluster"].astype(int)) - matched_left
        ),
        "unmatched_right_clusters": sorted(
            set(right_profiles["cluster"].astype(int)) - matched_right
        ),
        "mean_profile_distance": (
            float(sum(match["profile_distance"] for match in matches) / len(matches))
            if matches
            else None
        ),
        "max_profile_distance": (
            float(max(match["profile_distance"] for match in matches)) if matches else None
        ),
    }


def cluster_temporal_stability(
    sessions: pd.DataFrame, *, seed: int = 42
) -> tuple[pd.DataFrame, dict]:
    """Оценивает воспроизводимость KMeans на August, September и October.

    Для каждого месяца независимо вызывается :func:`user_clustering`; его строки получают split
    train, а k заново выбирается по silhouette. ARI рассчитывается только на пользователях,
    встреченных в обеих соседних месячных выборках. Дополнительно сохраняются числа пользователей,
    отсутствующих в каждом из месяцев (``left_only_users/right_only_users``), а не их
    идентификаторы. Эти счётчики показывают, насколько меняется состав месячной выборки.

    Args:
        sessions: Сессии, покрывающие август–октябрь. Фактические split исходных строк заменяются
            внутри месячной диагностики, но November не используется.
        seed: Единый random seed для независимых KMeans.

    Returns:
        Пару ``(assignments, report)``. Assignments содержит месяц, пользователя, кластер и его
        исходные признаки. Report включает выбранные k/silhouette, ARI, размеры общих популяций,
        сопоставление профилей и расстояния. Устойчивый профиль не гарантирует постоянное членство
        каждого пользователя; ARI измеряет именно совпадение разбиений.
    """
    monthly = {}
    assignment_parts = []
    for month in MONTH_WINDOWS:
        clustered, profiles, report = user_clustering(
            _month_sessions(sessions, month), seed=seed
        )
        monthly[month] = {"clustered": clustered, "profiles": profiles, "report": report}
        assignment_parts.append(clustered.assign(month=month))

    comparisons = {}
    for left_month, right_month in COMPARISON_WINDOWS:
        left = monthly[left_month]
        right = monthly[right_month]
        comparisons[f"{left_month}__{right_month}"] = {
            **_common_user_metrics(left["clustered"], right["clustered"]),
            **_profile_metrics(
                left["clustered"], left["profiles"], right["clustered"], right["profiles"]
            ),
        }

    report = {
        "method": "independent monthly log-scaled KMeans partitions with fixed seed",
        "seed": seed,
        "months": {
            month: {
                "users": monthly[month]["report"]["users"],
                "selected_clusters": monthly[month]["report"]["selected_clusters"],
                "selected_silhouette": monthly[month]["report"]["selected_silhouette"],
            }
            for month in MONTH_WINDOWS
        },
        "comparisons": comparisons,
        "profile_matching": (
            "Hungarian assignment on log-transformed raw profiles, scaled on combined "
            "monthly users; distance is Euclidean"
        ),
        "profiles": [
            {
                "month": month,
                "cluster": int(profile["cluster"]),
                "users": int(profile["users"]),
                **_profile_dict(profile),
            }
            for month in MONTH_WINDOWS
            for _, profile in monthly[month]["profiles"].iterrows()
        ],
        "november_test_used": False,
    }
    assignments = pd.concat(assignment_parts, ignore_index=True)
    output_columns = ["month", "user_id", "cluster"]
    feature_columns = [column for column in assignments.columns if column not in output_columns]
    return assignments.loc[:, [*output_columns, *feature_columns]], report

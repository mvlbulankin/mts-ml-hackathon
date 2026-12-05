"""Воспроизводимый отбор кандидатов на аномалии перемещений для предметного обзора.

Цель - увидеть разные типы сигналов существующего физического правила, а не получить ещё один alert
rate. Отобранные примеры не становятся автоматически разметкой и не позволяют вычислить
precision/recall.
"""

from __future__ import annotations

import pandas as pd

from telecom_analytics.baselines import movement_baseline


def _review_group_sizes(
    candidate_count: int, top_quota: int, borderline_quota: int, random_quota: int
) -> tuple[int, int, int]:
    if candidate_count >= 3:
        top = min(top_quota, candidate_count - 2)
        borderline = min(borderline_quota, candidate_count - top - 1)
        random = min(random_quota, candidate_count - top - borderline)
        return top, borderline, random
    if candidate_count == 2:
        return 1, 1, 0
    return candidate_count, 0, 0


def movement_anomaly_review(
    sessions: pd.DataFrame,
    *,
    seed: int = 42,
    review_size: int = 40,
    max_speed_kmh: float = 1000.0,
    min_distance_km: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    """Формирует стратифицированный набор validation-сигналов для ручного обзора.

    Сначала :func:`movement_baseline` получает кандидатов из train/validation, но в обзор входят
    только October validation. По умолчанию отбираются 16 самых быстрых, 14 ближайших к порогу
    сверху и 10 случайных из оставшихся. Случайная часть фиксируется seed; группы не пересекаются.
    Для маленького набора квоты уменьшаются без повторения строк.

    Args:
        sessions: Сессии с пользователем, координатами, временем и split.
        seed: Random seed случайной части обзора.
        review_size: Запрошенный размер от 30 до 50; фактический может быть меньше при нехватке
            кандидатов.
        max_speed_kmh: Порог скорости исходного правила.
        min_distance_km: Минимальное расстояние исходного правила.

    Returns:
        Пару ``(review, report)``. Review содержит признак ``review_group`` и отношение скорости к
        порогу. Report включает квоты, размер кандидатского пула и alert rate исходного правила.
        November не используется. Precision/recall не сообщаются, потому что разметки нет.

    Raises:
        ValueError: Если ``review_size`` вне диапазона 30–50.
    """
    if not 30 <= review_size <= 50:
        raise ValueError("review_size must be between 30 and 50")
    scoped = sessions.loc[sessions["split"].isin(["train", "validation"])].copy()
    anomalies, movement_report = movement_baseline(
        scoped, max_speed_kmh=max_speed_kmh, min_distance_km=min_distance_km
    )
    candidates = anomalies.loc[anomalies["split"] == "validation"].copy()
    candidates["speed_threshold_ratio"] = candidates["speed_kmh"] / max_speed_kmh
    candidates = candidates.sort_values(
        ["speed_kmh", "session_id"], ascending=[False, True], kind="stable"
    )

    top_quota = max(1, int(review_size * 0.4))
    borderline_quota = max(1, int(review_size * 0.35))
    random_quota = review_size - top_quota - borderline_quota
    top_count, borderline_count, random_count = _review_group_sizes(
        len(candidates), top_quota, borderline_quota, random_quota
    )
    top = candidates.head(top_count).assign(review_group="top")
    remaining = candidates.drop(index=top.index)
    borderline = remaining.sort_values(
        ["speed_kmh", "session_id"], ascending=[True, True], kind="stable"
    ).head(borderline_count).assign(review_group="borderline")
    remaining = remaining.drop(index=borderline.index)
    random = (
        remaining.sample(n=random_count, random_state=seed)
        .sort_values("session_id", kind="stable")
        .assign(review_group="random")
    )
    review = pd.concat([top, borderline, random], ignore_index=True)
    review["review_group"] = review["review_group"].astype("string")

    metrics = movement_report["metrics"]["validation"]
    report = {
        "method": (
            "top-speed, closest-above-threshold and seeded random candidates "
            "from the existing physical rule"
        ),
        "seed": seed,
        "requested_review_size": review_size,
        "review_size": len(review),
        "candidate_pool": len(candidates),
        "review_groups": review["review_group"].value_counts().to_dict(),
        "max_speed_kmh": max_speed_kmh,
        "min_distance_km": min_distance_km,
        "metrics": {"validation": metrics},
        "alert_rate": metrics["anomaly_rate"],
        "precision_recall_reported": False,
        "november_test_used": False,
        "limitation": (
            "Examples are candidates for domain review, not confirmed anomalies, data errors, "
            "equipment failures or root causes; no precision/recall is computed without labels."
        ),
    }
    return review, report

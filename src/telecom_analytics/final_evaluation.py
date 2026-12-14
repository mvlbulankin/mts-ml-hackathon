"""Однократная November-оценка заранее зафиксированного состава решений.

CatBoost выбран для длительности и прокси нагрузки, transition/persistence - для следующей станции.
Модуль также оценивает контракты неактивности и физическое правило перемещений. Отклонённые
conditional ranker и двухстадийный gate повторно на November не оцениваются. Модуль не выбирает
новые признаки или пороги по November и не сохраняет обученные модели.
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from telecom_analytics.baselines import movement_baseline, next_station_baseline
from telecom_analytics.duration_ml import duration_ml_experiment
from telecom_analytics.inactivity_contracts import inactivity_gap_contracts
from telecom_analytics.rolling_validation import _experiment_metric_rows
from telecom_analytics.station_load_ml import station_load_ml_experiment
from telecom_analytics.uncertainty import paired_cluster_bootstrap_deltas

FINAL_WINDOW = {
    "window": "november",
    "train_start": "2014-06-01",
    "validation_start": "2014-11-01",
    "validation_end": "2014-12-01",
}


def _final_sessions(sessions: pd.DataFrame) -> pd.DataFrame:
    """Формирует June–October train и November evaluation для финального прогона.

    November технически получает метку ``validation``, потому что предметные эксперименты
    используют validation-интерфейс. В report этот период остаётся финальным November test.
    Исходный split вне возвращаемой копии не изменяется.
    """
    train_start = pd.Timestamp(FINAL_WINDOW["train_start"])
    validation_start = pd.Timestamp(FINAL_WINDOW["validation_start"])
    validation_end = pd.Timestamp(FINAL_WINDOW["validation_end"])
    scoped = sessions.loc[
        (sessions["start_time"] >= train_start) & (sessions["start_time"] < validation_end)
    ].copy()
    scoped["split"] = np.where(scoped["start_time"] < validation_start, "train", "validation")
    return scoped


def final_november_evaluation(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    seed: int = 42,
    iterations: int = 100,
    bootstrap_replicates: int = 1_000,
    confidence_level: float = 0.95,
) -> tuple[pd.DataFrame, dict]:
    """Выполняет финальную November-оценку после завершения модельного выбора.

    Длительность и нагрузка обучаются на June–October с прежними признаками и конфигурацией. Их
    бейзлайны переобучаются и сравниваются на тех же November-строках. Для следующей станции
    вызывается только бейзлайн: отклонённые ML-кандидаты повторно на test не оцениваются. Для
    неактивности и перемещений вычисляются заранее выбранные контракты; кластеризация не имеет
    отдельной финальной predictive-метрики.

    Args:
        sessions: Сессии за июнь–ноябрь.
        stations: Полный справочник станций.
        seed: Seed моделей и воспроизводимых bootstrap-процедур.
        iterations: Зафиксированное число деревьев.
        bootstrap_replicates: Число пересэмплирований кластеров для доверительных интервалов,
            не менее 20.
        confidence_level: Уровень percentile-интервала.

    Returns:
        Пару ``(metrics, report)``. Metrics имеет тот же длинный формат, что и rolling-validation.
        Report собирает November-метрики задач, срезы, выбранные решения, ограничения и парные
        кластерные интервалы для разниц CatBoost с основными бейзлайнами.

    После однократного получения November-прогнозов строятся парные кластерные bootstrap-интервалы
    разницы CatBoost с иерархической медианой для длительности и с нулевым прогнозом для нагрузки.
    Модели не переобучаются в bootstrap-итерациях. Интервалы условны относительно ноября и
    вариации пользователей/станций; они не оценивают переносимость на другие месяцы.

    Функция не ведёт глобальный счётчик запусков и не проверяет rolling report. Решения должны быть
    зафиксированы до вызова. Повторная оценка не используется для их изменения. В ``solution.ipynb``
    вызов финальной оценки должен оставаться однократным.
    """
    final_sessions = _final_sessions(sessions)
    metric_rows = []

    duration_predictions, duration_report = duration_ml_experiment(
        final_sessions,
        seed=seed,
        iterations=iterations,
        train_end=FINAL_WINDOW["validation_start"],
        include_user_id=True,
    )
    metric_rows.extend(
        _experiment_metric_rows(
            task="duration",
            window=FINAL_WINDOW,
            report=duration_report,
            grouped_sections=[("errors_by_user_activity", "user_activity_")],
        )
    )
    duration_uncertainty = paired_cluster_bootstrap_deltas(
        duration_predictions,
        target_col="duration_seconds",
        candidate_col="catboost_prediction_seconds",
        baseline_columns={"hierarchical": "hierarchical_prediction_seconds"},
        cluster_col="user_id",
        metrics=("mae", "rmse"),
        n_bootstrap=bootstrap_replicates,
        confidence_level=confidence_level,
        seed=seed + 1,
    )
    del duration_predictions, duration_report
    gc.collect()

    load_predictions, load_report = station_load_ml_experiment(
        final_sessions,
        stations,
        seed=seed,
        iterations=iterations,
        validation_start=FINAL_WINDOW["validation_start"],
        validation_end=FINAL_WINDOW["validation_end"],
    )
    metric_rows.extend(
        _experiment_metric_rows(
            task="station_load",
            window=FINAL_WINDOW,
            report=load_report,
            grouped_sections=[
                ("errors_by_activity", ""),
                ("errors_by_station_popularity", "station_popularity_"),
            ],
        )
    )
    load_uncertainty = paired_cluster_bootstrap_deltas(
        load_predictions,
        target_col="session_count",
        candidate_col="catboost_prediction_session_count",
        baseline_columns={"zero": None},
        cluster_col="station_id",
        metrics=("mae", "rmse", "wape"),
        n_bootstrap=bootstrap_replicates,
        confidence_level=confidence_level,
        seed=seed + 2,
    )
    del load_predictions, load_report
    gc.collect()

    next_predictions, next_report = next_station_baseline(final_sessions, top_k=5)
    del next_predictions

    inactivity_outputs, inactivity_report = inactivity_gap_contracts(
        final_sessions,
        stations,
        validation_start=FINAL_WINDOW["validation_start"],
        validation_end=FINAL_WINDOW["validation_end"],
    )
    del inactivity_outputs

    movement_anomalies, movement_report = movement_baseline(final_sessions)
    del movement_anomalies, final_sessions
    gc.collect()

    report = {
        "method": "single final November evaluation after rolling-origin model selection",
        "evaluation_start": FINAL_WINDOW["validation_start"],
        "evaluation_end": FINAL_WINDOW["validation_end"],
        "november_evaluation_count": 1,
        "november_test_used": True,
        "seed": seed,
        "iterations": iterations,
        "feature_selection_frozen": True,
        "decisions": {"duration": "catboost", "station_load": "catboost"},
        "uncertainty": {
            "method": "paired percentile cluster bootstrap on fixed November predictions",
            "n_bootstrap": bootstrap_replicates,
            "confidence_level": confidence_level,
            "cluster_units": {"duration": "user_id", "station_load": "station_id"},
            "seeds": {"duration": seed + 1, "station_load": seed + 2},
            "interpretation": (
                "Δ = CatBoost − эталонный метод: отрицательные значения означают улучшение. "
                "Интервалы описывают вариацию между пользователями или станциями "
                "в пределах ноября; "
                "они не измеряют межмесячную неопределённость или неопределённость выбора модели. "
                "Прогнозы не переобучаются."
            ),
            "duration_vs_hierarchical": duration_uncertainty.to_dict(orient="records"),
            "station_load_vs_zero": load_uncertainty.to_dict(orient="records"),
        },
        "next_station": {
            "selected_method": "transition/persistence",
            "ml_evaluated": False,
            "reason": (
                "The conditional ranker and two-stage gate improved parts of real-change "
                "ranking but failed all-transition chronological validation and were rejected "
                "before final evaluation."
            ),
            "metrics": next_report["metrics"]["validation"],
        },
        "inactivity": inactivity_report,
        "movement": {
            "metrics": movement_report["metrics"]["validation"],
            "precision_recall_reported": False,
            "limitation": (
                "Physical-rule alerts remain unlabeled candidates; no precision/recall or "
                "root-cause claim is made."
            ),
        },
        "clustering": {
            "final_test_metric": False,
            "reason": (
                "Cluster stability was assessed on adjacent train/validation months; "
                "there is no predictive clustering metric for the final test."
            ),
        },
    }
    return pd.DataFrame(metric_rows), report

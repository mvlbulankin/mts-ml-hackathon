"""Rolling-origin проверка и выбор между CatBoost и простыми бейзлайнами.

Три окна оценивают август, сентябрь и октябрь с расширяющимся train. Конфигурация моделей
фиксирована; November не используется. Модуль сравнивает не только средние метрики, но и число
улучшенных окон и критичные срезы, чтобы не принять случайный или локальный прирост.
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from telecom_analytics.duration_ml import duration_ml_experiment
from telecom_analytics.station_load_ml import station_load_ml_experiment

ROLLING_WINDOWS = [
    {
        "window": "august",
        "train_start": "2014-06-01",
        "validation_start": "2014-08-01",
        "validation_end": "2014-09-01",
    },
    {
        "window": "september",
        "train_start": "2014-06-01",
        "validation_start": "2014-09-01",
        "validation_end": "2014-10-01",
    },
    {
        "window": "october",
        "train_start": "2014-06-01",
        "validation_start": "2014-10-01",
        "validation_end": "2014-11-01",
    },
]


def _window_sessions(sessions: pd.DataFrame, window: dict) -> pd.DataFrame:
    """Ограничивает сессии окном и заново назначает train/validation по его датам.

    Исходный split не сохраняется: всё до ``validation_start`` становится train, а оцениваемый
    месяц - validation. November остаётся вне всех окон. Более ранняя история доступна past-only
    признакам.
    """
    train_start = pd.Timestamp(window["train_start"])
    validation_start = pd.Timestamp(window["validation_start"])
    validation_end = pd.Timestamp(window["validation_end"])
    scoped = sessions.loc[
        (sessions["start_time"] >= train_start) & (sessions["start_time"] < validation_end)
    ].copy()
    scoped["split"] = np.where(
        scoped["start_time"] < validation_start, "train", "validation"
    )
    return scoped


def _metric_row(
    *,
    task: str,
    window: dict,
    slice_name: str,
    method: str,
    values: dict,
    train_rows: int,
) -> dict:
    return {
        "task": task,
        "window": window["window"],
        "validation_start": pd.Timestamp(window["validation_start"]),
        "validation_end": pd.Timestamp(window["validation_end"]),
        "slice": slice_name,
        "method": method,
        "train_rows": train_rows,
        "rows": values["rows"],
        "mae": values["mae"],
        "rmse": values["rmse"],
        "wape": values.get("wape", np.nan),
    }


def _experiment_metric_rows(
    *,
    task: str,
    window: dict,
    report: dict,
    grouped_sections: list[tuple[str, str]],
) -> list[dict]:
    rows = [
        _metric_row(
            task=task,
            window=window,
            slice_name="overall",
            method=method,
            values=values,
            train_rows=report["train_rows"],
        )
        for method, values in report["metrics"]["validation"].items()
    ]
    for section, slice_prefix in grouped_sections:
        for group, methods in report[section].items():
            rows.extend(
                _metric_row(
                    task=task,
                    window=window,
                    slice_name=f"{slice_prefix}{group}",
                    method=method,
                    values=values,
                    train_rows=report["train_rows"],
                )
                for method, values in methods.items()
            )
    return rows


def _critical_slice_stability(metrics: pd.DataFrame, task: str) -> dict[str, bool]:
    stability = {}
    for window in metrics["window"].unique():
        window_metrics = metrics.loc[
            (metrics["task"] == task) & (metrics["window"] == window)
        ]
        stable = True
        if task == "duration":
            critical = window_metrics.loc[
                window_metrics["slice"].str.startswith("user_activity_")
            ]
            for slice_name in critical["slice"].unique():
                slice_metrics = critical.loc[critical["slice"] == slice_name].set_index(
                    "method"
                )
                if slice_metrics.loc["catboost", "rows"] == 0:
                    continue
                stable &= bool(
                    slice_metrics.loc["catboost", "rmse"]
                    <= slice_metrics.loc["hierarchical", "rmse"]
                )
        else:
            critical = window_metrics.loc[
                window_metrics["slice"] == "active_hours"
            ].set_index("method")
            if critical.loc["catboost", "rows"] > 0:
                stable &= all(
                    critical.loc["catboost", metric] <= critical.loc[baseline, metric]
                    for baseline in ["zero", "previous_day", "seasonal_week"]
                    for metric in ["mae", "rmse", "wape"]
                )
        stability[str(window)] = bool(stable)
    return stability


def _task_decision(
    metrics: pd.DataFrame,
    *,
    task: str,
    baselines: list[str],
    metric_names: list[str],
    fallback: str,
) -> dict:
    overall = metrics.loc[(metrics["task"] == task) & (metrics["slice"] == "overall")]
    average = overall.groupby("method")[metric_names].mean()
    average_improved = all(
        average.loc["catboost", metric] < average.loc[baseline, metric]
        for baseline in baselines
        for metric in metric_names
    )
    window_improvements = {}
    window_deltas = {}
    for window, group in overall.groupby("window", sort=False):
        by_method = group.set_index("method")
        window_deltas[str(window)] = {
            baseline: {
                metric: float(by_method.loc["catboost", metric] - by_method.loc[baseline, metric])
                for metric in metric_names
            }
            for baseline in baselines
        }
        window_improvements[str(window)] = bool(
            all(
                by_method.loc["catboost", metric] < by_method.loc[baseline, metric]
                for baseline in baselines
                for metric in metric_names
            )
        )
    critical_by_window = _critical_slice_stability(metrics, task)
    windows_improved = sum(window_improvements.values())
    critical_slice_stable = all(critical_by_window.values())
    accepted = bool(
        average_improved and windows_improved >= 2 and critical_slice_stable
    )
    return {
        "candidate": "catboost",
        "baselines": baselines,
        "metric_names": metric_names,
        "average_metrics": {
            method: {metric: float(values[metric]) for metric in metric_names}
            for method, values in average.iterrows()
        },
        "average_deltas": {
            baseline: {
                metric: float(average.loc["catboost", metric] - average.loc[baseline, metric])
                for metric in metric_names
            }
            for baseline in baselines
        },
        "delta_definition": "catboost - baseline; negative values are improvements",
        "average_improved": bool(average_improved),
        "window_deltas": window_deltas,
        "window_improvements": window_improvements,
        "windows_improved": int(windows_improved),
        "critical_slice_by_window": critical_by_window,
        "critical_slice_stable": bool(critical_slice_stable),
        "accepted": accepted,
        "selected_method": "catboost" if accepted else fallback,
    }


def rolling_origin_validation(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    seed: int = 42,
    iterations: int = 100,
) -> tuple[pd.DataFrame, dict]:
    """Выбирает модели длительности и прокси нагрузки по трёх rolling-окнам.

    Для каждого окна заново обучаются CatBoost и пересчитываются бейзлайны с одинаковыми seed,
    iterations и строками оценки. Решение принимается независимо для двух задач.

    CatBoost должен:

    - строго улучшить все основные метрики относительно каждого бейзлайна в среднем;
    - сделать это минимум в двух из трёх отдельных окон;
    - не деградировать критичные срезы ни в одном окне.

    Для длительности критичны RMSE по группам активности пользователей. Для нагрузки активные часы
    сравниваются по MAE/RMSE/WAPE со всеми тремя бейзлайнами. Пустая cold-группа не создаёт
    фиктивную деградацию. При отказе выбираются hierarchical медиана или нулевой прогноз нагрузки.

    Args:
        sessions: Сессии как минимум за июнь–октябрь.
        stations: Полный справочник для сетки нагрузки.
        seed: Общий seed всех окон.
        iterations: Фиксированное число деревьев CatBoost.

    Returns:
        Пару ``(metrics, report)``. Metrics - длинная таблица ``task/window/slice/method`` с числом
        строк и MAE/RMSE/WAPE. Report содержит средние значения, дельты ``catboost - baseline``,
        решения по окнам и критичным срезам и выбранный метод. Next-station кандидаты отклонены в
        предварительных хронологических экспериментах; November остаётся нетронутым.
    """
    metric_rows = []
    for window in ROLLING_WINDOWS:
        window_sessions = _window_sessions(sessions, window)
        duration_predictions, duration_report = duration_ml_experiment(
            window_sessions,
            seed=seed,
            iterations=iterations,
            train_end=window["validation_start"],
        )
        metric_rows.extend(
            _experiment_metric_rows(
                task="duration",
                window=window,
                report=duration_report,
                grouped_sections=[("errors_by_user_activity", "user_activity_")],
            )
        )
        del duration_predictions, duration_report

        load_predictions, load_report = station_load_ml_experiment(
            window_sessions,
            stations,
            seed=seed,
            iterations=iterations,
            validation_start=window["validation_start"],
            validation_end=window["validation_end"],
        )
        metric_rows.extend(
            _experiment_metric_rows(
                task="station_load",
                window=window,
                report=load_report,
                grouped_sections=[
                    ("errors_by_activity", ""),
                    ("errors_by_station_popularity", "station_popularity_"),
                ],
            )
        )
        del load_predictions, load_report, window_sessions
        gc.collect()

    metrics = pd.DataFrame(metric_rows)
    decisions = {
        "duration": _task_decision(
            metrics,
            task="duration",
            baselines=["global_median", "hierarchical"],
            metric_names=["mae", "rmse"],
            fallback="hierarchical",
        ),
        "station_load": _task_decision(
            metrics,
            task="station_load",
            baselines=["zero", "previous_day", "seasonal_week"],
            metric_names=["mae", "rmse", "wape"],
            fallback="zero",
        ),
    }
    report = {
        "method": "fixed-configuration rolling-origin validation",
        "windows": {
            window["window"]: {
                key: value for key, value in window.items() if key != "window"
            }
            for window in ROLLING_WINDOWS
        },
        "candidates": {"duration": "catboost", "station_load": "catboost"},
        "decisions": decisions,
        "next_station": {
            "rolling_evaluated": False,
            "selected_method": "transition/persistence",
            "reason": (
                "The two-stage gate did not improve all-transition chronological validation. "
                "The inner-train threshold experiment selected the always-stay boundary and "
                "did not improve real-change MRR on October."
            ),
            "november_test_used": False,
        },
        "november_test_used": False,
    }
    return metrics, report

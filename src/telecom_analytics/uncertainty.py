"""Парные кластерные bootstrap-интервалы для разницы регрессионных метрик.

Пересэмплируются целые пользовательские или станционные кластеры, а не отдельные строки. Это
сохраняет зависимость повторных сессий одного пользователя и часовых наблюдений одной станции.
Интервалы условны относительно оцениваемого периода и не измеряют сезонную неопределённость.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_ALLOWED_METRICS = {"mae", "rmse", "wape"}


def _factorize_clusters(values: pd.Series) -> np.ndarray:
    """Кодирует кластеры; строки без ID считаются независимыми наблюдениями."""
    codes, _ = pd.factorize(values, sort=False)
    missing_positions = np.flatnonzero(codes < 0)
    if len(missing_positions):
        next_code = int(codes.max()) + 1
        codes[missing_positions] = np.arange(
            next_code, next_code + len(missing_positions), dtype="int64"
        )
    return codes.astype("int64", copy=False)


def _cluster_sums(
    cluster_codes: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
    cluster_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Суммирует размер кластера, абсолютную и квадратичную ошибки."""
    error = predicted - actual
    row_counts = np.bincount(cluster_codes, minlength=cluster_count).astype("float64")
    absolute_error = np.bincount(
        cluster_codes, weights=np.abs(error), minlength=cluster_count
    )
    squared_error = np.bincount(
        cluster_codes, weights=np.square(error), minlength=cluster_count
    )
    return row_counts, absolute_error, squared_error


def paired_cluster_bootstrap_deltas(
    predictions: pd.DataFrame,
    *,
    target_col: str,
    candidate_col: str,
    baseline_columns: dict[str, str | None],
    cluster_col: str,
    metrics: tuple[str, ...] = ("mae", "rmse"),
    n_bootstrap: int = 1_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> pd.DataFrame:
    """Строит percentile CI для ``candidate - baseline`` на парных кластерах.

    Для каждой итерации с возвращением выбирается то же число кластеров, что было в данных.
    Сессии пользователя или все часы станции переносятся вместе. Модель не переобучается: функция
    пересэмплирует уже полученные прогнозы и факты.

    Args:
        predictions: Таблица прогнозов на одном и том же наборе строк.
        target_col: Название столбца с фактическим значением.
        candidate_col: Столбец прогнозов сравниваемой модели.
        baseline_columns: Имена бейзлайнов и их столбцы. ``None`` означает нулевой прогноз.
        cluster_col: Единица пересэмплирования, например ``user_id`` или ``station_id``.
        metrics: Поддерживаются ``mae``, ``rmse`` и ``wape``.
        n_bootstrap: Число bootstrap-итераций, не менее 20.
        confidence_level: Уровень percentile-интервала.
        seed: Seed генератора случайных чисел.

    Returns:
        Таблица с точечной разницей, доверительным интервалом и флагом, что весь интервал
        находится ниже нуля (ошибка candidate ниже ошибки baseline).

    Notes:
        Интервал относится к вариации пользователей/станций в фиксированном временном окне.
        Он не является оценкой неопределённости между месяцами или гарантией качества в production.
        Отсутствующий ID рассматривается как отдельный кластер на каждую строку.
    """
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame")
    if not baseline_columns:
        raise ValueError("At least one baseline is required")
    if n_bootstrap < 20:
        raise ValueError("n_bootstrap must be at least 20")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")
    if not metrics or not set(metrics).issubset(_ALLOWED_METRICS):
        raise ValueError(f"metrics must be selected from {sorted(_ALLOWED_METRICS)}")

    required = {target_col, candidate_col, cluster_col}
    required.update(column for column in baseline_columns.values() if column is not None)
    missing_columns = required.difference(predictions.columns)
    if missing_columns:
        raise KeyError(f"Missing prediction columns: {sorted(missing_columns)}")

    actual_all = pd.to_numeric(predictions[target_col], errors="coerce").to_numpy(
        dtype="float64", na_value=np.nan
    )
    candidate_all = pd.to_numeric(predictions[candidate_col], errors="coerce").to_numpy(
        dtype="float64", na_value=np.nan
    )
    baseline_arrays: dict[str, np.ndarray] = {}
    valid = np.isfinite(actual_all) & np.isfinite(candidate_all)
    for name, column in baseline_columns.items():
        if column is None:
            baseline = np.zeros(len(predictions), dtype="float64")
        else:
            baseline = pd.to_numeric(predictions[column], errors="coerce").to_numpy(
                dtype="float64", na_value=np.nan
            )
        baseline_arrays[name] = baseline
        valid &= np.isfinite(baseline)

    if not valid.any():
        raise ValueError("No rows with finite actual and prediction values")

    actual = actual_all[valid]
    candidate = candidate_all[valid]
    cluster_codes = _factorize_clusters(predictions.loc[valid, cluster_col].reset_index(drop=True))
    cluster_count = int(cluster_codes.max()) + 1 if len(cluster_codes) else 0
    if cluster_count < 2:
        raise ValueError("At least two clusters are required for a cluster bootstrap")

    cluster_rows, candidate_abs, candidate_sq = _cluster_sums(
        cluster_codes, actual, candidate, cluster_count
    )
    actual_abs = np.bincount(
        cluster_codes, weights=np.abs(actual), minlength=cluster_count
    )
    total_rows = float(cluster_rows.sum())
    rng = np.random.default_rng(seed)
    alpha = (1 - confidence_level) / 2
    rows: list[dict[str, object]] = []

    for baseline_name, baseline_all in baseline_arrays.items():
        baseline = baseline_all[valid]
        baseline_rows, baseline_abs, baseline_sq = _cluster_sums(
            cluster_codes, actual, baseline, cluster_count
        )
        if not np.array_equal(cluster_rows, baseline_rows):
            raise RuntimeError("Paired comparison rows differ between candidate and baseline")

        point_values = {
            "mae": (
                float(candidate_abs.sum() / total_rows),
                float(baseline_abs.sum() / total_rows),
            ),
            "rmse": (
                float(np.sqrt(candidate_sq.sum() / total_rows)),
                float(np.sqrt(baseline_sq.sum() / total_rows)),
            ),
        }
        if "wape" in metrics:
            denominator = float(actual_abs.sum())
            point_values["wape"] = (
                float(candidate_abs.sum() / denominator) if denominator > 0 else np.nan,
                float(baseline_abs.sum() / denominator) if denominator > 0 else np.nan,
            )

        bootstrap_deltas = {metric: [] for metric in metrics}
        for _ in range(n_bootstrap):
            sampled_codes = rng.integers(0, cluster_count, size=cluster_count)
            cluster_weights = np.bincount(sampled_codes, minlength=cluster_count)
            sampled_rows = float(np.dot(cluster_weights, cluster_rows))
            if sampled_rows <= 0:
                continue

            candidate_mae = float(np.dot(cluster_weights, candidate_abs) / sampled_rows)
            baseline_mae = float(np.dot(cluster_weights, baseline_abs) / sampled_rows)
            candidate_rmse = float(np.sqrt(np.dot(cluster_weights, candidate_sq) / sampled_rows))
            baseline_rmse = float(np.sqrt(np.dot(cluster_weights, baseline_sq) / sampled_rows))
            sampled_actual_abs = float(np.dot(cluster_weights, actual_abs))
            candidate_wape = (
                float(np.dot(cluster_weights, candidate_abs) / sampled_actual_abs)
                if sampled_actual_abs > 0
                else np.nan
            )
            baseline_wape = (
                float(np.dot(cluster_weights, baseline_abs) / sampled_actual_abs)
                if sampled_actual_abs > 0
                else np.nan
            )
            values = {
                "mae": candidate_mae - baseline_mae,
                "rmse": candidate_rmse - baseline_rmse,
                "wape": candidate_wape - baseline_wape,
            }
            for metric in metrics:
                if np.isfinite(values[metric]):
                    bootstrap_deltas[metric].append(values[metric])

        for metric in metrics:
            draws = np.asarray(bootstrap_deltas[metric], dtype="float64")
            if len(draws) < max(20, int(0.8 * n_bootstrap)):
                raise RuntimeError(f"Too few valid bootstrap draws for {metric}")
            lower, upper = np.quantile(draws, [alpha, 1 - alpha])
            candidate_value, baseline_value = point_values[metric]
            rows.append(
                {
                    "baseline": baseline_name,
                    "metric": metric,
                    "rows": int(total_rows),
                    "clusters": cluster_count,
                    "candidate_value": candidate_value,
                    "baseline_value": baseline_value,
                    "delta_candidate_minus_baseline": candidate_value - baseline_value,
                    "ci_lower": float(lower),
                    "ci_upper": float(upper),
                    "confidence_level": confidence_level,
                    "bootstrap_replicates": len(draws),
                    "improvement_supported": bool(upper < 0),
                }
            )

    return pd.DataFrame(rows)

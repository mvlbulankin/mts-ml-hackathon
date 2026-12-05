"""Раздельные контракты завершённой и текущей наблюдаемой неактивности станций.

Завершённый интервал уже закрыт следующей сессией и имеет известную длительность. Текущий интервал
на почасовой сетке ещё не завершён и даёт сигнал при превышении train-порога. Один текущий интервал
может порождать много hourly-строк, поэтому его alert rate нельзя напрямую сравнивать с долей
завершённых gap.
"""

from __future__ import annotations

import pandas as pd

from telecom_analytics.baselines import inactivity_baseline
from telecom_analytics.data import SPLIT_BOUNDARIES


def _current_inactivity_intervals(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    station_statistics: pd.DataFrame,
    global_threshold: float,
    *,
    validation_start: str | pd.Timestamp | None = None,
    validation_end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Вычисляет длительность текущей неактивности для каждого подходящего station-hour.

    ``merge_asof`` находит последнюю сессию строго до текущего часа. Затем остаются только часы без
    новых сессий и с непустой прошлой историей. Пороги заранее получены из train; неизвестной
    станции назначается глобальный fallback.

    Знаменатель текущего alert rate — только эти оцениваемые строки, а не вся исходная сетка. Конец
    набора данных правосторонне обрывает интервал, поэтому сигнал не доказывает простой или отказ.
    """
    validation_start = pd.Timestamp(
        SPLIT_BOUNDARIES["validation_start"] if validation_start is None else validation_start
    )
    validation_end = pd.Timestamp(
        SPLIT_BOUNDARIES["test_start"] if validation_end is None else validation_end
    )
    hours = pd.date_range(
        validation_start, validation_end - pd.Timedelta(hours=1), freq="h", name="hour_start"
    )
    grid = stations.loc[:, ["station_id"]].merge(hours.to_frame(), how="cross")
    grid["station_id"] = grid["station_id"].astype("int32")
    grid = grid.sort_values(["hour_start", "station_id"], kind="stable")

    history = sessions.loc[
        sessions["station_id"].notna() & sessions["start_time"].notna(),
        ["station_id", "start_time"],
    ].rename(columns={"start_time": "last_session_start"})
    history["station_id"] = history["station_id"].astype("int32")
    history = history.sort_values(["last_session_start", "station_id"], kind="stable")
    current = pd.merge_asof(
        grid,
        history,
        left_on="hour_start",
        right_on="last_session_start",
        by="station_id",
        allow_exact_matches=False,
    )

    active_hours = sessions.loc[sessions["station_id"].notna(), ["station_id", "start_time"]].copy()
    active_hours["station_id"] = active_hours["station_id"].astype("int32")
    active_hours["hour_start"] = active_hours["start_time"].dt.floor("h")
    active_hours = (
        active_hours.groupby(["station_id", "hour_start"], observed=True)
        .size()
        .rename("session_count")
        .reset_index()
    )
    current = current.merge(
        active_hours,
        on=["station_id", "hour_start"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    current["session_count"] = current["session_count"].fillna(0)
    current = current.loc[
        current["last_session_start"].notna() & (current["session_count"] == 0)
    ].copy()
    current["observed_inactivity_seconds"] = (
        current["hour_start"] - current["last_session_start"]
    ).dt.total_seconds()
    station_statistics = station_statistics.copy()
    station_statistics["station_id"] = station_statistics["station_id"].astype("int32")
    current = current.merge(
        station_statistics.loc[:, ["station_id", "alert_threshold_seconds"]],
        on="station_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    current["alert_threshold_seconds"] = current["alert_threshold_seconds"].fillna(
        global_threshold
    )
    current["is_long_observed_inactivity"] = (
        current["observed_inactivity_seconds"] > current["alert_threshold_seconds"]
    )
    current["split"] = "validation"
    output_columns = [
        "station_id",
        "hour_start",
        "last_session_start",
        "split",
        "observed_inactivity_seconds",
        "alert_threshold_seconds",
        "is_long_observed_inactivity",
    ]
    return current.loc[:, output_columns].sort_values(
        ["station_id", "hour_start"], kind="stable"
    ).reset_index(drop=True)


def inactivity_gap_contracts(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    quantile: float = 0.99,
    min_alert_gap_seconds: int = 3600,
    validation_start: str | pd.Timestamp | None = None,
    validation_end: str | pd.Timestamp | None = None,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Возвращает раздельные результаты для завершённых и текущих интервалов неактивности.

    Сначала :func:`inactivity_baseline` обучает медианы и пороги на train и возвращает все оценённые
    завершённые validation-gap. Те же station-specific пороги train-квантили ``quantile``
    (по умолчанию p99) используются для текущего hourly сигнала: будущие validation/test-наблюдения
    не влияют на статистики.

    Args:
        sessions: Train/validation-сессии; строки от ``validation_end`` и далее исключаются.
        stations: Полный справочник станций для почасовой сетки текущих интервалов.
        quantile: Train-квантиль для порога, по умолчанию p99.
        min_alert_gap_seconds: Минимально допустимый порог, по умолчанию 3600 секунд.
        validation_start: Начало оцениваемого окна, по умолчанию 1 октября.
        validation_end: Не включаемый конец окна, по умолчанию 1 ноября.

    Returns:
        Пару ``(outputs, report)``. ``outputs["completed_intervals"]`` содержит завершённые gap,
        их прогноз и длительность; ``outputs["current_intervals"]`` — station-hour, последнюю
        прошлую сессию, текущую длительность и булев сигнал. Report разделяет MAE/RMSE завершённых
        интервалов и текущий alert rate. Поле ``november_test_used`` отражает границы переданного
        окна.

        ML-модель не добавляется. Текущие интервалы незавершены и right-censored на границе данных;
        оба результата описывают наблюдения, а не подтверждённый простой, деградацию или root cause.
    """
    validation_start = pd.Timestamp(
        SPLIT_BOUNDARIES["validation_start"] if validation_start is None else validation_start
    )
    validation_end = pd.Timestamp(
        SPLIT_BOUNDARIES["test_start"] if validation_end is None else validation_end
    )
    scoped = sessions.loc[
        sessions["split"].isin(["train", "validation"])
        & (sessions["start_time"] < validation_end)
    ].copy()
    completed, completed_report = inactivity_baseline(
        scoped,
        quantile=quantile,
        min_alert_gap_seconds=min_alert_gap_seconds,
        return_all_intervals=True,
    )
    station_statistics = pd.DataFrame(completed_report["station_statistics"])
    global_threshold = completed_report["global_alert_threshold_seconds"]
    current = _current_inactivity_intervals(
        scoped,
        stations,
        station_statistics,
        global_threshold,
        validation_start=validation_start,
        validation_end=validation_end,
    )
    completed = completed.rename(
        columns={
            "gap_seconds": "observed_inactivity_seconds",
            "predicted_gap_seconds": "predicted_observed_inactivity_seconds",
            "is_long_gap": "is_long_observed_inactivity",
        }
    )

    alert_count = int(current["is_long_observed_inactivity"].sum())
    example_columns = [
        "station_id",
        "hour_start",
        "last_session_start",
        "observed_inactivity_seconds",
        "alert_threshold_seconds",
    ]
    examples = current.loc[current["is_long_observed_inactivity"]].sort_values(
        ["observed_inactivity_seconds", "station_id", "hour_start"],
        ascending=[False, True, True],
        kind="stable",
    )
    examples = examples.drop_duplicates("station_id")
    report = {
        "method": "separate completed-gap regression and current hourly observed-inactivity signal",
        "validation_start": validation_start.isoformat(),
        "validation_end": validation_end.isoformat(),
        "quantile": quantile,
        "min_alert_gap_seconds": min_alert_gap_seconds,
        "completed": {
            "rows": len(completed),
            "metrics": completed_report["metrics"]["validation"],
            "global_train_median_seconds": completed_report[
                "global_train_median_gap_seconds"
            ],
            "global_train_quantile_seconds": completed_report[
                "global_train_quantile_seconds"
            ],
        },
        "current": {
            "rows": len(current),
            "alerts": alert_count,
            "alert_rate": alert_count / len(current) if len(current) else 0.0,
            "global_fallback_threshold_seconds": global_threshold,
            "examples": examples.loc[:, example_columns].head(20).to_dict(orient="records"),
        },
        "ml_model_added": False,
        "november_test_used": validation_start >= pd.Timestamp(SPLIT_BOUNDARIES["test_start"]),
        "limitation": (
            "Current intervals are unfinished and right-censored at the dataset boundary. "
            "Signals describe observed inactivity, not confirmed downtime, degradation "
            "or root cause."
        ),
    }
    outputs = {"completed_intervals": completed, "current_intervals": current}
    return outputs, report

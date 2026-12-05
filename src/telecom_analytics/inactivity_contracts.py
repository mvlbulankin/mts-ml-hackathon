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


def _session_history(sessions: pd.DataFrame, timestamp_name: str) -> pd.DataFrame:
    """Нормализует валидную историю станций для merge_asof и контекста наблюдения."""
    history = sessions.loc[
        sessions["station_id"].notna() & sessions["start_time"].notna(),
        ["station_id", "start_time"],
    ].rename(columns={"start_time": timestamp_name})
    history["station_id"] = history["station_id"].astype("int32")
    return history.sort_values([timestamp_name, "station_id"], kind="stable")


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

    ``merge_asof`` находит последнюю сессию строго до текущего часа. Остаются только часы с
    непустой прошлой историей. Сессия позже внутри часа не удаляет состояние на его начало. Пороги
    заранее получены из train; неизвестной станции назначается глобальный fallback.

    Знаменатель текущего alert rate - только эти оцениваемые строки, а не вся исходная сетка. Конец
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

    history = _session_history(sessions, "last_session_start")
    current = pd.merge_asof(
        grid,
        history,
        left_on="hour_start",
        right_on="last_session_start",
        by="station_id",
        allow_exact_matches=False,
    )

    current = current.loc[current["last_session_start"].notna()].copy()
    current["observed_inactivity_seconds"] = (
        current["hour_start"] - current["last_session_start"]
    ).dt.total_seconds()
    station_statistics = station_statistics.copy()
    station_statistics["station_id"] = station_statistics["station_id"].astype("int32")
    current = current.merge(
        station_statistics.loc[:, ["station_id", "alert_threshold_seconds", "train_gaps"]],
        on="station_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    current["used_global_fallback"] = current["alert_threshold_seconds"].isna()
    current["alert_threshold_seconds"] = current["alert_threshold_seconds"].fillna(
        global_threshold
    )
    current["train_gaps"] = current["train_gaps"].fillna(0).astype("int32")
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
        "train_gaps",
        "used_global_fallback",
        "is_long_observed_inactivity",
    ]
    return current.loc[:, output_columns].sort_values(
        ["station_id", "hour_start"], kind="stable"
    ).reset_index(drop=True)


def _network_context(
    sessions: pd.DataFrame, episode_hours: pd.DatetimeIndex
) -> pd.DataFrame:
    """Возвращает сетевую активность, завершившуюся до каждого начала эпизода."""
    observed = _session_history(sessions, "session_start")
    observed["hour_start"] = observed["session_start"].dt.floor("h")
    hourly = observed.groupby("hour_start", sort=True, observed=True).agg(
        network_sessions=("station_id", "size"), active_stations=("station_id", "nunique")
    )
    station_hours = observed.drop_duplicates(["station_id", "hour_start"])
    stations_by_hour = station_hours.groupby("hour_start", sort=False, observed=True)[
        "station_id"
    ].agg(tuple)
    hours = pd.date_range(hourly.index.min(), episode_hours.max(), freq="h", name="hour_start")
    hourly = hourly.reindex(hours, fill_value=0)
    context = pd.DataFrame(index=hours)
    context["previous_hour_network_sessions"] = hourly["network_sessions"].shift(1).fillna(0)
    context["previous_hour_active_stations"] = hourly["active_stations"].shift(1).fillna(0)
    context["previous_24h_network_sessions"] = (
        hourly["network_sessions"].rolling(24, min_periods=1).sum().shift(1).fillna(0)
    )

    active_counts: dict[int, int] = {}
    active_stations = {}
    station_sets = stations_by_hour.to_dict()
    for hour in hours:
        for station_id in station_sets.get(hour - pd.Timedelta(hours=1), ()):
            active_counts[station_id] = active_counts.get(station_id, 0) + 1
        for station_id in station_sets.get(hour - pd.Timedelta(hours=25), ()):
            remaining = active_counts[station_id] - 1
            if remaining:
                active_counts[station_id] = remaining
            else:
                del active_counts[station_id]
        active_stations[hour] = len(active_counts)
    context["previous_24h_active_stations"] = pd.Series(active_stations, dtype="int64")
    return context.reindex(episode_hours).fillna(0).astype("int64")


def _signal_episodes(
    current: pd.DataFrame, sessions: pd.DataFrame, validation_end: pd.Timestamp
) -> pd.DataFrame:
    """Объединяет непрерывные hourly-сигналы одного незавершённого интервала.

    Новый эпизод начинается после часа без сигнала, при смене последней наблюдавшейся сессии или
    станции. Последний alert-hour не объявляется моментом окончания неактивности: интервал может
    продолжаться после окна оценки.
    """
    columns = [
        "station_id",
        "last_session_start",
        "episode_start_hour",
        "last_alert_hour",
        "alert_hours",
        "observed_inactivity_seconds_at_start",
        "observed_inactivity_seconds_at_last_alert",
        "alert_threshold_seconds",
        "train_gaps",
        "used_global_fallback",
        "first_session_start",
        "simultaneous_alert_stations",
        "previous_hour_network_sessions",
        "previous_hour_active_stations",
        "previous_24h_network_sessions",
        "previous_24h_active_stations",
        "next_session_start",
        "touches_observation_boundary",
        "is_right_censored",
    ]
    alerts = current.loc[
        current["is_long_observed_inactivity"],
        [
            "station_id",
            "hour_start",
            "last_session_start",
            "observed_inactivity_seconds",
            "alert_threshold_seconds",
            "train_gaps",
            "used_global_fallback",
        ],
    ].copy()
    if alerts.empty:
        return pd.DataFrame(columns=columns)
    alerts = alerts.sort_values(["station_id", "hour_start"], kind="stable")
    previous = alerts.groupby("station_id", sort=False, observed=True).shift()
    new_episode = (
        alerts["station_id"].ne(alerts["station_id"].shift())
        | alerts["hour_start"].sub(previous["hour_start"]).ne(pd.Timedelta(hours=1))
        | alerts["last_session_start"].ne(previous["last_session_start"])
    )
    alerts["_episode_group"] = new_episode.cumsum()
    episodes = (
        alerts.groupby("_episode_group", sort=False, observed=True)
        .agg(
            station_id=("station_id", "first"),
            last_session_start=("last_session_start", "first"),
            episode_start_hour=("hour_start", "first"),
            last_alert_hour=("hour_start", "last"),
            alert_hours=("hour_start", "size"),
            observed_inactivity_seconds_at_start=("observed_inactivity_seconds", "first"),
            observed_inactivity_seconds_at_last_alert=("observed_inactivity_seconds", "last"),
            alert_threshold_seconds=("alert_threshold_seconds", "first"),
            train_gaps=("train_gaps", "first"),
            used_global_fallback=("used_global_fallback", "first"),
        )
        .reset_index(drop=True)
    )
    history = _session_history(sessions, "next_session_start")
    first_sessions = history.groupby("station_id", sort=False, observed=True)[
        "next_session_start"
    ].min()
    episodes["first_session_start"] = episodes["station_id"].map(first_sessions)
    simultaneous = alerts.groupby("hour_start", sort=False, observed=True)[
        "station_id"
    ].nunique()
    episodes["simultaneous_alert_stations"] = (
        episodes["episode_start_hour"].map(simultaneous).fillna(0).astype("int32")
    )
    episode_hours = pd.DatetimeIndex(episodes["episode_start_hour"].unique()).sort_values()
    network = _network_context(sessions, episode_hours)
    for column in network.columns:
        episodes[column] = episodes["episode_start_hour"].map(network[column]).astype("int64")

    episodes["_episode_order"] = range(len(episodes))
    episodes = pd.merge_asof(
        episodes.sort_values(["last_alert_hour", "station_id"], kind="stable"),
        history,
        left_on="last_alert_hour",
        right_on="next_session_start",
        by="station_id",
        direction="forward",
        allow_exact_matches=True,
    )
    episodes = episodes.sort_values("_episode_order", kind="stable").drop(
        columns="_episode_order"
    )
    episodes["touches_observation_boundary"] = episodes["last_alert_hour"].eq(
        validation_end - pd.Timedelta(hours=1)
    )
    episodes["is_right_censored"] = episodes["next_session_start"].isna()
    return episodes.loc[:, columns].reset_index(drop=True)


def _episode_summary(episodes: pd.DataFrame) -> dict:
    if episodes.empty:
        return {
            "count": 0,
            "stations": 0,
            "median_alert_hours": None,
            "max_alert_hours": 0,
            "right_censored": 0,
            "touches_observation_boundary": 0,
            "new_by_day": [],
        }
    starts = episodes.assign(day=episodes["episode_start_hour"].dt.strftime("%Y-%m-%d"))
    new_by_day = (
        starts.groupby("day", sort=True, observed=True)
        .size()
        .rename("episodes")
        .reset_index()
    )
    return {
        "count": int(len(episodes)),
        "stations": int(episodes["station_id"].nunique()),
        "median_alert_hours": float(episodes["alert_hours"].median()),
        "max_alert_hours": int(episodes["alert_hours"].max()),
        "right_censored": int(episodes["is_right_censored"].sum()),
        "touches_observation_boundary": int(
            episodes["touches_observation_boundary"].sum()
        ),
        "new_by_day": [
            {"day": str(row["day"]), "episodes": int(row["episodes"])}
            for _, row in new_by_day.iterrows()
        ],
    }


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
        их прогноз и длительность; ``outputs["current_intervals"]`` - состояние на начало часа по
        сессиям строго раньше него; ``outputs["signal_episodes"]`` объединяет непрерывные сигналы
        одного интервала и добавляет past-only контекст наблюдения. Report разделяет MAE/RMSE
        завершённых интервалов, hourly alert rate и сводку эпизодов. Поле ``november_test_used``
        отражает границы переданного окна.

        ML-модель не используется. Текущие интервалы незавершены и right-censored на границе данных;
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
    episodes = _signal_episodes(current, scoped, validation_end)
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
            "episodes": _episode_summary(episodes),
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
    outputs = {
        "completed_intervals": completed,
        "current_intervals": current,
        "signal_episodes": episodes,
    }
    return outputs, report

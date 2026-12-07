"""Проверяем предупреждение о паузе на исходных и изменённых сессиях."""

import numpy as np
import pandas as pd

from telecom_baseline.baselines import haversine_km
from telecom_baseline.data import SPLIT_BOUNDARIES

HOUR = pd.Timedelta(hours=1)
CONTROL = "Исходный ряд"
INCIDENT = "Копия с инцидентом"


def _hourly_counts(starts, hours):
    return starts.dt.floor("h").value_counts().reindex(hours, fill_value=0)


def _cause(row):
    if row.nearby_expected < 1:
        return "Слишком мало подключений рядом, чтобы судить о причине"
    if row.nearby_count == 0 or row.nearby_count < row.nearby_low:
        return "Возможно общее снижение спроса или сбой сбора данных в районе"
    return "Возможен локальный сбой связи или регистрации сессий"


def _monitor(starts, reference, gaps):
    """Принимаем решение по завершении часа. Событие на границе откроет новый час."""
    result = reference.copy()
    result["observed"] = _hourly_counts(starts, result.index)
    result["decision_time"] = result.index + HOUR
    times = pd.DatetimeIndex(starts.sort_values())
    positions = times.searchsorted(result["decision_time"], side="left") - 1
    result["last_start"] = times.take(positions, allow_fill=True, fill_value=pd.NaT)
    result["elapsed_min"] = (result["decision_time"] - result["last_start"]).dt.total_seconds() / 60
    result["threshold_min"] = max(60, gaps.quantile(0.99))
    unusual = (
        result["observed"].eq(0)
        & result["expected"].ge(1)
        & result["elapsed_min"].gt(result["threshold_min"])
    )

    # Пока последнее подключение то же, все превышения относятся к одной паузе.
    first = result.loc[unusual].drop_duplicates("last_start").index
    result["alert"] = result.index.isin(first)
    result["cause"] = ""
    result["similar_gaps"] = 0
    result["remaining_min"] = np.nan
    for hour in first:
        row = result.loc[hour]
        remaining = gaps.loc[gaps >= row.elapsed_min] - row.elapsed_min
        result.at[hour, "cause"] = _cause(row)
        result.at[hour, "similar_gaps"] = len(remaining)
        if not remaining.empty:
            result.at[hour, "remaining_min"] = remaining.median()
    return result


def incident_demo(sessions, stations, start, end, *, station_id=None, radius_km=2):
    """Скрываем начала сессий одной станции в интервале [start, end)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    train_start = pd.Timestamp(SPLIT_BOUNDARIES["train_start"])
    cutoff = pd.Timestamp(SPLIT_BOUNDARIES["validation_start"])
    test_start = pd.Timestamp(SPLIT_BOUNDARIES["test_start"])
    if not cutoff <= start < end <= test_start:
        raise ValueError("Для демонстрации выберите интервал внутри октября")
    if start != start.floor("h") or end != end.floor("h") or radius_km <= 0:
        raise ValueError("Укажите границы полных часов и положительный радиус")

    train = sessions["start_time"].between(train_start, cutoff, inclusive="left")
    popularity = sessions.loc[train, "station_id"].value_counts()
    if popularity.empty:
        raise ValueError("Нет станций в обучающей выборке")
    if station_id is None:
        station_id = int(popularity.idxmax())
    points = stations.set_index("station_id").loc[popularity.index]
    point = points.loc[station_id]
    distance = haversine_km(
        point.station_latitude,
        point.station_longitude,
        points.station_latitude,
        points.station_longitude,
    )
    neighbors = points.index[(points.index != station_id) & (distance <= radius_km)]

    left, right = max(cutoff, start - 2 * HOUR), min(test_start, end + 3 * HOUR)
    period = sessions["start_time"].between(train_start, right, inclusive="left")
    starts = sessions.loc[period & sessions["station_id"].eq(station_id), "start_time"]
    nearby = sessions.loc[period & sessions["station_id"].isin(neighbors), "start_time"]
    history = starts.loc[starts < cutoff].sort_values()
    gaps = history.diff().dt.total_seconds().div(60)
    gaps = gaps.loc[gaps > 0]
    if gaps.empty:
        raise ValueError("Для расчёта порога нужны хотя бы два разных времени подключения")

    hours = pd.date_range(train_start, right, inclusive="left", freq="h", name="hour_start")
    counts = pd.DataFrame(
        {
            "station": _hourly_counts(history, hours),
            "nearby_count": _hourly_counts(nearby, hours),
            "hour": hours.hour,
            "weekend": hours.day_of_week >= 5,
        },
        index=hours,
    )
    past = counts.loc[hours < cutoff].groupby(["hour", "weekend"])
    typical = past.agg(
        expected=("station", "mean"),
        nearby_expected=("nearby_count", "mean"),
        nearby_low=("nearby_count", lambda x: x.quantile(0.1)),
    )
    reference = counts.loc[hours >= cutoff].drop(columns="station")
    reference = reference.join(typical, on=["hour", "weekend"])

    hidden = starts.between(start, end, inclusive="left")
    streams = {CONTROL: starts, INCIDENT: starts.loc[~hidden]}
    timelines = []
    for label, events in streams.items():
        timeline = _monitor(events, reference, gaps)
        window = timeline.loc[timeline.index >= left]
        timelines.append(window.assign(scenario=label, station_id=station_id))
    timeline = pd.concat(timelines).reset_index()
    alerts = timeline.loc[timeline["alert"]].copy()

    # Сроки инцидента и следующее подключение используем только после решения.
    alerts["delay_min"] = ((alerts["decision_time"] - start).dt.total_seconds() / 60).where(
        alerts["scenario"].eq(INCIDENT) & alerts["hour_start"].between(start, end, inclusive="left")
    )
    alerts["next_start"] = pd.to_datetime(
        [
            streams[row.scenario].loc[streams[row.scenario] >= row.decision_time].min()
            for row in alerts.itertuples()
        ]
    )
    alerts["actual_min"] = (alerts["next_start"] - alerts["decision_time"]).dt.total_seconds() / 60
    alerts["error_min"] = (alerts["actual_min"] - alerts["remaining_min"]).abs()
    return timeline, alerts, neighbors


def compare_incident_windows(sessions, stations, starts, ranks=(1, 100, 500), hours=4):
    """Проверяем одинаковые пропуски на станциях с разной частотой подключений."""
    train = sessions.loc[sessions["split"] == "train", "station_id"].dropna()
    counts = train.value_counts().rename_axis("station_id").reset_index(name="sessions")
    counts = counts.sort_values(["sessions", "station_id"], ascending=[False, True])
    results = []
    for rank in ranks:
        if rank > len(counts):
            continue
        station = int(counts.iloc[rank - 1]["station_id"])
        for start in starts:
            start = pd.Timestamp(start)
            end = start + hours * HOUR
            timeline, alerts, _ = incident_demo(sessions, stations, start, end, station_id=station)
            window = timeline.loc[timeline["hour_start"].between(start, end, inclusive="left")]
            control = window.loc[window["scenario"] == CONTROL]
            signals = alerts.loc[alerts["delay_min"].notna()].sort_values("decision_time")
            results.append({
                "rank": rank, "station_id": station, "start": start,
                "removed": int(control["observed"].sum()), "control": int(control["alert"].sum()),
                "alerts": len(signals), "delay_min": signals["delay_min"].min(),
            })
    return pd.DataFrame(results)

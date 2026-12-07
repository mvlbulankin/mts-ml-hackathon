"""Past-only контекст активности соседних станций для observed-inactivity анализа."""

from __future__ import annotations

import numpy as np
import pandas as pd

from telecom_analytics.baselines import haversine_km
from telecom_analytics.data import SPLIT_BOUNDARIES

HOUR = pd.Timedelta(hours=1)


def neighbor_activity_context(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    station_id: int,
    decision_time: str | pd.Timestamp,
    radii_km: tuple[float, ...] = (1.0, 2.0, 5.0),
) -> pd.DataFrame:
    """Сравнивает активность соседей перед решением с их train-нормой.

    Для каждого радиуса возвращается доля соседних станций, у которых была хотя бы одна сессия в
    предыдущем полном часе. Та же доля вычисляется на всех однотипных train-часах, включая нулевые.
    Соседями считаются только станции с train-историей, поэтому будущие станции не меняют coverage.

    Args:
        sessions: Сессии со ``station_id/start_time/split``. Validation-наблюдения до decision_time
            разрешены; более поздние строки игнорируются.
        stations: Справочник с координатами станций.
        station_id: Станция, для которой строится контекст; она должна иметь train-историю.
        decision_time: Полный час внутри October validation. Активность измеряется за предыдущий
            час.
        radii_km: Положительные радиусы в километрах; по умолчанию 1, 2 и 5 км.

    Returns:
        По одной строке на радиус: coverage, число и доля активных соседей, p10 и медиана
        train-нормы.
        ``context_available=False`` означает отсутствие соседей; тогда метрики остаются NaN.

    Raises:
        ValueError: Если момент не является полным часом October, радиус некорректен или у целевой
            станции нет train-истории.
    """
    decision_time = pd.Timestamp(decision_time)
    if decision_time != decision_time.floor("h"):
        raise ValueError("Neighbor context decision_time must be a whole hour")
    validation_start = pd.Timestamp(SPLIT_BOUNDARIES["validation_start"])
    test_start = pd.Timestamp(SPLIT_BOUNDARIES["test_start"])
    if not validation_start <= decision_time < test_start:
        raise ValueError("Neighbor context decision_time must be inside October validation")
    radii = tuple(sorted({float(radius) for radius in radii_km}))
    if not radii or any(not np.isfinite(radius) or radius <= 0 for radius in radii):
        raise ValueError("Neighbor context radii must be positive finite numbers")

    train_mask = sessions["split"].eq("train")
    train_station_ids = sessions.loc[
        train_mask & sessions["station_id"].notna(), "station_id"
    ].unique()
    station_table = stations.set_index("station_id")
    points = station_table.loc[station_table.index.intersection(train_station_ids)]
    if station_id not in points.index:
        raise ValueError(f"Station {station_id} has no train history")
    point = points.loc[station_id]
    distance = haversine_km(
        point.station_latitude,
        point.station_longitude,
        points.station_latitude,
        points.station_longitude,
    )

    previous_hour = decision_time - HOUR
    observed_mask = sessions["start_time"].between(previous_hour, decision_time, inclusive="left")
    train_history = sessions.loc[
        train_mask & sessions["station_id"].notna() & sessions["start_time"].notna(),
        ["station_id", "start_time"],
    ].copy()
    train_history["hour_start"] = train_history["start_time"].dt.floor("h")
    train_history = train_history.drop_duplicates(["station_id", "hour_start"])
    train_hours = pd.date_range(
        pd.Timestamp(SPLIT_BOUNDARIES["train_start"]), validation_start, inclusive="left", freq="h"
    )
    matching_hours = train_hours[
        (train_hours.hour == previous_hour.hour)
        & (train_hours.day_of_week == previous_hour.day_of_week)
    ]

    rows = []
    for radius in radii:
        neighbors = points.index[(points.index != station_id) & (distance <= radius)]
        neighbor_count = len(neighbors)
        if neighbor_count == 0:
            rows.append(
                {
                    "station_id": int(station_id),
                    "decision_time": decision_time,
                    "previous_hour_start": previous_hour,
                    "radius_km": radius,
                    "neighbors": 0,
                    "active_neighbors": 0,
                    "active_fraction": np.nan,
                    "train_p10": np.nan,
                    "train_median": np.nan,
                    "context_available": False,
                }
            )
            continue

        active_neighbors = sessions.loc[
            sessions["station_id"].isin(neighbors) & observed_mask, "station_id"
        ].nunique()
        active_by_hour = (
            train_history.loc[train_history["station_id"].isin(neighbors)]
            .groupby("hour_start", sort=True)["station_id"]
            .size()
        )
        baseline = active_by_hour.reindex(matching_hours, fill_value=0) / neighbor_count
        rows.append(
            {
                "station_id": int(station_id),
                "decision_time": decision_time,
                "previous_hour_start": previous_hour,
                "radius_km": radius,
                "neighbors": int(neighbor_count),
                "active_neighbors": int(active_neighbors),
                "active_fraction": active_neighbors / neighbor_count,
                "train_p10": float(baseline.quantile(0.1)),
                "train_median": float(baseline.median()),
                "context_available": True,
            }
        )
    return pd.DataFrame(rows)

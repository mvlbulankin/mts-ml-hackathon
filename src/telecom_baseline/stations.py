from __future__ import annotations

import numpy as np
import pandas as pd

STATION_COLUMNS = ["station_id", "station_latitude", "station_longitude"]


def make_station_table(coordinates: pd.DataFrame, decimals: int) -> pd.DataFrame:
    """Create deterministic station IDs from distinct rounded coordinate pairs."""
    stations = coordinates.loc[:, ["latitude", "longitude"]].dropna().copy()
    stations = stations.round(decimals).drop_duplicates()
    stations = stations.rename(
        columns={"latitude": "station_latitude", "longitude": "station_longitude"}
    )
    stations = stations.sort_values(
        ["station_latitude", "station_longitude"], kind="stable"
    ).reset_index(drop=True)
    stations.insert(0, "station_id", np.arange(len(stations), dtype="int32"))
    return stations.loc[:, STATION_COLUMNS]


def attach_station_ids(
    sessions: pd.DataFrame, stations: pd.DataFrame, decimals: int
) -> pd.DataFrame:
    rounded = sessions.copy()
    rounded["_station_latitude"] = rounded["latitude"].round(decimals)
    rounded["_station_longitude"] = rounded["longitude"].round(decimals)
    merged = rounded.merge(
        stations,
        how="left",
        left_on=["_station_latitude", "_station_longitude"],
        right_on=["station_latitude", "station_longitude"],
        validate="many_to_one",
        sort=False,
    )
    merged["station_id"] = merged["station_id"].astype("Int32")
    return merged.drop(
        columns=["_station_latitude", "_station_longitude", "station_latitude", "station_longitude"]
    )

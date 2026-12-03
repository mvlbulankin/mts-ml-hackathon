import pandas as pd

from telecom_baseline.stations import attach_station_ids, make_station_table


def test_station_ids_are_stable_and_preserve_missing_coordinates() -> None:
    coordinates = pd.DataFrame(
        {
            "latitude": [31.0000004, 30.0, 31.0000004, None, 30.0],
            "longitude": [121.0000004, 120.0, 121.0000004, 121.0, 120.0],
        }
    )
    stations = make_station_table(coordinates, decimals=6)
    sessions = attach_station_ids(coordinates, stations, decimals=6)

    assert len(stations) == 2
    assert sessions["station_id"].tolist() == [1, 0, 1, pd.NA, 0]
    assert sessions["station_id"].dtype == "Int32"

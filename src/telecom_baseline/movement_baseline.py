from __future__ import annotations

import logging

import duckdb

from telecom_baseline.evaluation import sql_string, write_json
from telecom_baseline.m1_config import M1Settings

LOGGER = logging.getLogger(__name__)

HAVERSINE = """
    2 * 6371.0088 * ASIN(SQRT(LEAST(1.0,
        POWER(SIN(RADIANS(latitude - previous_latitude) / 2), 2)
        + COS(RADIANS(previous_latitude)) * COS(RADIANS(latitude))
        * POWER(SIN(RADIANS(longitude - previous_longitude) / 2), 2)
    )))
"""


def run_movement_baseline(settings: M1Settings) -> dict:
    settings.ensure_directories()
    output_path = settings.prediction_dir / "movement_anomalies.parquet"
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE VIEW sessions AS SELECT * FROM read_parquet("
            f"{sql_string(settings.m0.sessions_glob)})"
        )
        connection.execute(
            f"""
            CREATE TEMP VIEW movement_transitions AS
            WITH ordered AS (
                SELECT session_id, user_id, station_id, latitude, longitude,
                       start_time, end_time, split,
                       LAG(station_id) OVER user_order AS previous_station_id,
                       LAG(latitude) OVER user_order AS previous_latitude,
                       LAG(longitude) OVER user_order AS previous_longitude,
                       LAG(end_time) OVER user_order AS previous_end_time
                FROM sessions
                WHERE user_id IS NOT NULL AND station_id IS NOT NULL
                WINDOW user_order AS (PARTITION BY user_id ORDER BY start_time, session_id)
            ), distances AS (
                SELECT *, DATE_DIFF('second', previous_end_time, start_time) AS gap_seconds,
                       {HAVERSINE} AS distance_km
                FROM ordered
                WHERE previous_station_id IS NOT NULL
            )
            SELECT *, CASE WHEN gap_seconds > 0
                           THEN distance_km / (gap_seconds / 3600.0) END AS speed_kmh
            FROM distances
            """
        )
        connection.execute(
            f"""
            CREATE TEMP VIEW scored_movement AS
            SELECT *, gap_seconds > 0
                   AND distance_km > {settings.min_distance_km}
                   AND speed_kmh > {settings.max_speed_kmh} AS is_anomaly
            FROM movement_transitions
            """
        )
        connection.execute(
            f"""
            COPY (
                SELECT session_id, user_id, split, previous_station_id, station_id,
                       previous_end_time, start_time, gap_seconds, distance_km, speed_kmh
                FROM scored_movement
                WHERE is_anomaly AND split IN ('train', 'validation', 'test')
                ORDER BY speed_kmh DESC, session_id
            ) TO {sql_string(output_path)} (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        summary = connection.execute(
            """
            SELECT split, COUNT(*) AS transitions,
                   COUNT(*) FILTER (WHERE gap_seconds > 0) AS evaluable_transitions,
                   COUNT(*) FILTER (WHERE gap_seconds <= 0) AS non_positive_gaps,
                   COUNT(*) FILTER (WHERE is_anomaly) AS anomalies,
                   COUNT(*) FILTER (WHERE is_anomaly)
                       / COUNT(*) FILTER (WHERE gap_seconds > 0) AS anomaly_rate
            FROM scored_movement
            WHERE split IN ('train', 'validation', 'test')
            GROUP BY split
            ORDER BY split
            """
        ).fetchdf()
        examples = connection.execute(
            """
            SELECT session_id, split, previous_station_id, station_id,
                   gap_seconds, distance_km, speed_kmh
            FROM scored_movement
            WHERE is_anomaly AND split IN ('validation', 'test')
            ORDER BY speed_kmh DESC, session_id
            LIMIT 20
            """
        ).fetchdf()

    report = {
        "method": "transparent physical rule on consecutive valid user sessions",
        "max_speed_kmh": settings.max_speed_kmh,
        "min_distance_km": settings.min_distance_km,
        "speed_definition": "haversine distance / seconds between previous end and current start",
        "metrics": {
            row["split"]: {key: value for key, value in row.items() if key != "split"}
            for row in summary.to_dict(orient="records")
        },
        "validation_test_examples": examples.to_dict(orient="records"),
        "limitation": (
            "No ground-truth movement anomalies are available; review examples before use."
        ),
    }
    write_json(report, settings.report_dir / "movement_anomalies.json")
    LOGGER.info("Movement baseline: %s", report["metrics"])
    return report

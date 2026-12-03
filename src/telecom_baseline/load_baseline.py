from __future__ import annotations

import logging

import duckdb

from telecom_baseline.evaluation import sql_string, write_json
from telecom_baseline.m1_config import M1Settings

LOGGER = logging.getLogger(__name__)


def _metrics_by_split(connection: duckdb.DuckDBPyConnection, prediction_column: str) -> dict:
    frame = connection.execute(
        f"""
        SELECT split, COUNT(*) AS rows,
               AVG(ABS(session_count - {prediction_column})) AS mae,
               SQRT(AVG(POWER(session_count - {prediction_column}, 2))) AS rmse,
               SUM(ABS(session_count - {prediction_column}))
                   / NULLIF(SUM(ABS(session_count)), 0) AS wape,
               SUM(session_count) AS actual_sessions,
               AVG(CASE WHEN session_count = 0 THEN 1.0 ELSE 0.0 END) AS actual_zero_ratio
        FROM scored_load
        GROUP BY split
        ORDER BY split
        """
    ).fetchdf()
    return {
        row["split"]: {key: value for key, value in row.items() if key != "split"}
        for row in frame.to_dict(orient="records")
    }


def run_load_baseline(settings: M1Settings) -> dict:
    settings.ensure_directories()
    station_hours_path = settings.target_dir / "station_hours.parquet"
    predictions_path = settings.prediction_dir / "station_load.parquet"
    week_lag = settings.seasonal_lag_hours
    day_lag = 24
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE VIEW sessions AS SELECT * FROM read_parquet("
            f"{sql_string(settings.m0.sessions_glob)})"
        )
        connection.execute(
            "CREATE VIEW stations AS SELECT * FROM read_parquet("
            f"{sql_string(settings.m0.stations_path)})"
        )
        train_start = settings.m0.split["train_start"]
        test_end = settings.m0.split["test_end"]
        validation_start = settings.m0.split["validation_start"]
        test_start = settings.m0.split["test_start"]
        connection.execute(
            f"""
            COPY (
                WITH hours AS (
                    SELECT hour_start
                    FROM GENERATE_SERIES(
                        {sql_string(train_start)}::TIMESTAMP,
                        {sql_string(test_end)}::TIMESTAMP - INTERVAL '1 hour',
                        INTERVAL '1 hour'
                    ) AS generated(hour_start)
                ), observed AS (
                    SELECT station_id, DATE_TRUNC('hour', start_time) AS hour_start,
                           COUNT(*) AS session_count
                    FROM sessions
                    WHERE station_id IS NOT NULL
                    GROUP BY station_id, hour_start
                )
                SELECT grid.station_id, hours.hour_start,
                       COALESCE(observed.session_count, 0)::INTEGER AS session_count,
                       CASE
                           WHEN hours.hour_start < {sql_string(validation_start)}::TIMESTAMP
                               THEN 'train'
                           WHEN hours.hour_start < {sql_string(test_start)}::TIMESTAMP
                               THEN 'validation'
                           ELSE 'test'
                       END AS split
                FROM hours
                CROSS JOIN stations AS grid
                LEFT JOIN observed
                  ON grid.station_id = observed.station_id
                 AND hours.hour_start = observed.hour_start
            ) TO {sql_string(station_hours_path)} (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        connection.execute(
            "CREATE VIEW station_hours AS SELECT * FROM read_parquet("
            f"{sql_string(station_hours_path)})"
        )
        prediction_query = f"""
            WITH lagged AS (
                SELECT station_id, hour_start, session_count, split,
                       LAG(session_count, {week_lag}) OVER (
                           PARTITION BY station_id ORDER BY hour_start
                       ) AS predicted_session_count,
                       LAG(session_count, {day_lag}) OVER (
                           PARTITION BY station_id ORDER BY hour_start
                       ) AS previous_day_prediction
                FROM station_hours
            )
            SELECT * FROM lagged
            WHERE split IN ('validation', 'test')
              AND predicted_session_count IS NOT NULL
              AND previous_day_prediction IS NOT NULL
        """
        connection.execute(
            f"COPY ({prediction_query}) TO {sql_string(predictions_path)} "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        connection.execute(f"CREATE TEMP VIEW scored_load AS {prediction_query}")
        metrics = {
            "seasonal_week": _metrics_by_split(connection, "predicted_session_count"),
            "previous_day": _metrics_by_split(connection, "previous_day_prediction"),
            "zero": _metrics_by_split(connection, "0"),
        }
        coverage = connection.execute(
            """
            SELECT split, COUNT(*) AS station_hours,
                   SUM(session_count) AS sessions,
                   COUNT(DISTINCT station_id) AS stations
            FROM station_hours
            GROUP BY split ORDER BY split
            """
        ).fetchdf()

    report = {
        "method": "comparison of seasonal-week, previous-day and zero baselines",
        "seasonal_lag_hours": week_lag,
        "previous_day_lag_hours": day_lag,
        "target": "sessions started per station-hour, including zero-activity hours",
        "metrics": metrics,
        "coverage": coverage.to_dict(orient="records"),
    }
    write_json(report, settings.report_dir / "station_load.json")
    LOGGER.info("Load baseline: %s", report["metrics"])
    return report

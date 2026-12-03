from __future__ import annotations

import logging

import duckdb

from telecom_baseline.evaluation import sql_string, write_json
from telecom_baseline.m1_config import M1Settings

LOGGER = logging.getLogger(__name__)


def run_inactivity_baseline(settings: M1Settings) -> dict:
    settings.ensure_directories()
    thresholds_path = settings.target_dir / "inactivity_station_thresholds.parquet"
    alerts_path = settings.prediction_dir / "inactivity_alerts.parquet"
    quantile = settings.station_gap_quantile
    minimum = settings.min_alert_gap_seconds
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE VIEW sessions AS SELECT * FROM read_parquet("
            f"{sql_string(settings.m0.sessions_glob)})"
        )
        connection.execute(
            """
            CREATE TEMP VIEW station_gaps AS
            WITH ordered AS (
                SELECT session_id, station_id, start_time, split,
                       LAG(start_time) OVER station_order AS previous_start_time
                FROM sessions
                WHERE station_id IS NOT NULL
                WINDOW station_order AS (PARTITION BY station_id ORDER BY start_time, session_id)
            )
            SELECT session_id, station_id, previous_start_time, start_time, split,
                   DATE_DIFF('second', previous_start_time, start_time) AS gap_seconds
            FROM ordered
            WHERE previous_start_time IS NOT NULL
            """
        )
        station_statistics = connection.execute(
            f"""
            SELECT station_id, COUNT(*) AS train_gaps,
                   MEDIAN(gap_seconds) AS predicted_gap_seconds,
                   QUANTILE_CONT(gap_seconds, {quantile}) AS train_gap_quantile_seconds,
                   GREATEST(QUANTILE_CONT(gap_seconds, {quantile}), {minimum})
                       AS alert_threshold_seconds
            FROM station_gaps
            WHERE split = 'train' AND gap_seconds > 0
            GROUP BY station_id
            """
        ).fetchdf()
        global_statistics = connection.execute(
            f"""
            SELECT MEDIAN(gap_seconds), QUANTILE_CONT(gap_seconds, {quantile})
            FROM station_gaps
            WHERE split = 'train' AND gap_seconds > 0
            """
        ).fetchall()[0]
        global_median, global_quantile = global_statistics
        station_statistics.to_parquet(thresholds_path, index=False, compression="zstd")
        connection.register("station_statistics_df", station_statistics)
        connection.execute("CREATE VIEW station_statistics AS SELECT * FROM station_statistics_df")
        scored_query = f"""
            SELECT gaps.session_id, gaps.station_id, gaps.previous_start_time,
                   gaps.start_time, gaps.split, gaps.gap_seconds,
                   COALESCE(stats.predicted_gap_seconds, {global_median})
                       AS predicted_gap_seconds,
                   COALESCE(stats.alert_threshold_seconds,
                            GREATEST({global_quantile}, {minimum}))
                       AS alert_threshold_seconds,
                   gaps.gap_seconds > COALESCE(
                       stats.alert_threshold_seconds, GREATEST({global_quantile}, {minimum})
                   ) AS is_long_gap
            FROM station_gaps AS gaps
            LEFT JOIN station_statistics AS stats USING (station_id)
            WHERE gaps.split IN ('validation', 'test') AND gaps.gap_seconds > 0
        """
        connection.execute(f"CREATE TEMP VIEW scored_gaps AS {scored_query}")
        connection.execute(
            f"""
            COPY (
                SELECT * FROM scored_gaps WHERE is_long_gap
                ORDER BY gap_seconds DESC, session_id
            ) TO {sql_string(alerts_path)} (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        metrics = connection.execute(
            """
            SELECT split, COUNT(*) AS gaps,
                   AVG(ABS(gap_seconds - predicted_gap_seconds)) AS mae,
                   SQRT(AVG(POWER(gap_seconds - predicted_gap_seconds, 2))) AS rmse,
                   COUNT(*) FILTER (WHERE is_long_gap) AS long_gaps,
                   COUNT(*) FILTER (WHERE is_long_gap) / COUNT(*) AS long_gap_rate
            FROM scored_gaps
            GROUP BY split ORDER BY split
            """
        ).fetchdf()
        examples = connection.execute(
            """
            SELECT session_id, station_id, split, previous_start_time, start_time,
                   gap_seconds, predicted_gap_seconds, alert_threshold_seconds
            FROM scored_gaps
            WHERE is_long_gap
            ORDER BY gap_seconds DESC, session_id
            LIMIT 20
            """
        ).fetchdf()

    report = {
        "method": "train station median inter-arrival gap and station-specific quantile alert",
        "station_gap_quantile": quantile,
        "min_alert_gap_seconds": minimum,
        "global_train_median_gap_seconds": global_median,
        "global_train_quantile_seconds": global_quantile,
        "metrics": {
            row["split"]: {key: value for key, value in row.items() if key != "split"}
            for row in metrics.to_dict(orient="records")
        },
        "longest_validation_test_gaps": examples.to_dict(orient="records"),
        "limitation": (
            "Inter-arrival gaps measure observed station inactivity, "
            "not confirmed equipment downtime."
        ),
    }
    write_json(report, settings.report_dir / "station_inactivity.json")
    LOGGER.info("Inactivity baseline: %s", report["metrics"])
    return report

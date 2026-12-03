from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from telecom_baseline.evaluation import regression_metrics, sql_string, write_json
from telecom_baseline.m1_config import M1Settings

LOGGER = logging.getLogger(__name__)


def predict_duration_from_medians(
    evaluation: pd.DataFrame,
    station_hour_medians: pd.DataFrame,
    station_medians: pd.DataFrame,
    hour_medians: pd.DataFrame,
    global_median: float,
) -> pd.DataFrame:
    """Apply station-hour -> station -> hour -> global median fallbacks."""
    result = evaluation.merge(
        station_hour_medians,
        on=["station_id", "hour"],
        how="left",
        validate="many_to_one",
        sort=False,
    )
    result = result.merge(
        station_medians, on="station_id", how="left", validate="many_to_one", sort=False
    )
    result = result.merge(hour_medians, on="hour", how="left", validate="many_to_one", sort=False)
    result["predicted_duration_seconds"] = (
        result["station_hour_prediction"]
        .fillna(result["station_prediction"])
        .fillna(result["hour_prediction"])
        .fillna(global_median)
    )
    conditions = [
        result["station_hour_prediction"].notna(),
        result["station_prediction"].notna(),
        result["hour_prediction"].notna(),
    ]
    result["baseline_level"] = np.select(
        conditions, ["station_hour", "station", "hour"], default="global"
    )
    return result


def run_duration_baseline(settings: M1Settings) -> dict:
    settings.ensure_directories()
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE VIEW sessions AS SELECT * FROM read_parquet("
            f"{sql_string(settings.m0.sessions_glob)})"
        )
        common_filter = "split = 'train' AND duration_seconds >= 0"
        station_hour_medians = connection.execute(
            f"""
            SELECT station_id, DATE_PART('hour', start_time)::INTEGER AS hour,
                   MEDIAN(duration_seconds) AS station_hour_prediction
            FROM sessions
            WHERE {common_filter} AND station_id IS NOT NULL
            GROUP BY station_id, hour
            """
        ).fetchdf()
        station_medians = connection.execute(
            f"""
            SELECT station_id, MEDIAN(duration_seconds) AS station_prediction
            FROM sessions
            WHERE {common_filter} AND station_id IS NOT NULL
            GROUP BY station_id
            """
        ).fetchdf()
        hour_medians = connection.execute(
            f"""
            SELECT DATE_PART('hour', start_time)::INTEGER AS hour,
                   MEDIAN(duration_seconds) AS hour_prediction
            FROM sessions
            WHERE {common_filter}
            GROUP BY hour
            """
        ).fetchdf()
        global_median = connection.execute(
            f"SELECT MEDIAN(duration_seconds) FROM sessions WHERE {common_filter}"
        ).fetchone()[0]
        evaluation = connection.execute(
            """
            SELECT session_id, station_id, split, duration_seconds,
                   DATE_PART('hour', start_time)::INTEGER AS hour
            FROM sessions
            WHERE split IN ('validation', 'test') AND duration_seconds >= 0
            ORDER BY session_id
            """
        ).fetchdf()

    predictions = predict_duration_from_medians(
        evaluation,
        station_hour_medians,
        station_medians,
        hour_medians,
        global_median,
    )
    metrics = {}
    for split, group in predictions.groupby("split", sort=True):
        metrics[split] = {
            "hierarchical": regression_metrics(
                group["duration_seconds"], group["predicted_duration_seconds"]
            ),
            "global_median": regression_metrics(
                group["duration_seconds"],
                np.full(len(group), global_median, dtype="float64"),
            ),
        }
    fallback_usage = {
        split: group["baseline_level"].value_counts().to_dict()
        for split, group in predictions.groupby("split", sort=True)
    }
    report = {
        "method": "hierarchical train medians: station-hour, station, hour, global",
        "global_train_median_seconds": global_median,
        "metrics": metrics,
        "fallback_usage": fallback_usage,
    }
    output_columns = [
        "session_id",
        "split",
        "duration_seconds",
        "predicted_duration_seconds",
        "baseline_level",
    ]
    predictions.loc[:, output_columns].to_parquet(
        settings.prediction_dir / "session_duration.parquet", index=False, compression="zstd"
    )
    station_hour_medians.to_parquet(
        settings.target_dir / "duration_station_hour_medians.parquet",
        index=False,
        compression="zstd",
    )
    write_json(report, settings.report_dir / "session_duration.json")
    LOGGER.info("Duration baseline: %s", metrics)
    return report

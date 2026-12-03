from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from telecom_baseline.config import Settings


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _records(connection: duckdb.DuckDBPyConnection, query: str) -> list[dict]:
    return connection.execute(query).fetchdf().to_dict(orient="records")


def _json_default(value: Any) -> Any:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def audit(settings: Settings) -> dict:
    if not list(settings.sessions_dir.glob("*.parquet")):
        raise FileNotFoundError(f"No processed Parquet files found in {settings.sessions_dir}")

    settings.report_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE VIEW sessions AS SELECT * FROM read_parquet("
            f"{_sql_string(settings.sessions_glob)})"
        )
        connection.execute(
            "CREATE VIEW stations AS SELECT * FROM read_parquet("
            f"{_sql_string(str(settings.stations_path))})"
        )

        summary = connection.execute(
            """
            SELECT
                COUNT(*) AS total_sessions,
                COUNT(DISTINCT user_id) AS unique_users,
                COUNT(DISTINCT station_id) AS unique_stations,
                MIN(start_time) AS first_session_start,
                MAX(start_time) AS last_session_start,
                COUNT(*) FILTER (WHERE user_id IS NULL) AS missing_user_id,
                COUNT(*) FILTER (
                    WHERE start_time IS NULL OR end_time IS NULL
                ) AS missing_timestamps,
                COUNT(*) FILTER (
                    WHERE latitude IS NULL OR longitude IS NULL
                ) AS missing_coordinates,
                COUNT(*) FILTER (
                    WHERE (latitude IS NULL) <> (longitude IS NULL)
                ) AS partially_missing_coordinates,
                COUNT(*) FILTER (
                    WHERE latitude IS NOT NULL AND longitude IS NOT NULL AND station_id IS NULL
                ) AS coordinates_without_station,
                COUNT(*) FILTER (WHERE duration_seconds < 0) AS negative_durations,
                COUNT(*) FILTER (WHERE duration_seconds = 0) AS zero_durations,
                COUNT(*) FILTER (WHERE duration_seconds = 10800) AS durations_exactly_10800,
                COUNT(*) FILTER (WHERE duration_seconds > 10800) AS durations_above_10800,
                COUNT(*) FILTER (
                    WHERE (latitude IS NOT NULL AND latitude NOT BETWEEN -90 AND 90)
                        OR (longitude IS NOT NULL AND longitude NOT BETWEEN -180 AND 180)
                ) AS invalid_coordinates,
                COUNT(*) FILTER (
                    WHERE start_time IS NOT NULL
                        AND (
                            "month" != YEAR(start_time) * 100 + MONTH(start_time)
                            OR "day" != DAY(start_time)
                        )
                ) AS month_or_day_mismatches
            FROM sessions
            """
        ).fetchone()
        summary_columns = [item[0] for item in connection.description]
        summary_dict = dict(zip(summary_columns, summary, strict=True))

        split_counts = _records(
            connection,
            """
            SELECT
                split,
                COUNT(*) AS sessions,
                COUNT(DISTINCT user_id) AS users,
                COUNT(DISTINCT station_id) AS stations,
                MIN(start_time) AS first_start,
                MAX(start_time) AS last_start
            FROM sessions
            GROUP BY split
            ORDER BY CASE split
                WHEN 'train' THEN 1 WHEN 'validation' THEN 2
                WHEN 'test' THEN 3 ELSE 4 END
            """,
        )
        monthly_counts = _records(
            connection,
            """
            SELECT
                "month",
                COUNT(*) AS sessions,
                COUNT(DISTINCT user_id) AS users,
                COUNT(DISTINCT station_id) AS stations,
                COUNT(*) FILTER (
                    WHERE latitude IS NULL OR longitude IS NULL
                ) AS missing_coordinates,
                MIN(start_time) AS first_start,
                MAX(start_time) AS last_start
            FROM sessions
            GROUP BY "month"
            ORDER BY "month"
            """,
        )
        source_counts = _records(
            connection,
            """
            SELECT source_file, COUNT(*) AS sessions, MIN(source_row) AS first_row,
                   MAX(source_row) AS last_row
            FROM sessions
            GROUP BY source_file
            ORDER BY source_file
            """,
        )
        start_date_day_offsets = _records(
            connection,
            """
            SELECT DATE_DIFF(
                'day',
                MAKE_DATE(
                    CAST("month" / 100 AS INTEGER),
                    CAST("month" % 100 AS INTEGER),
                    "day"
                ),
                CAST(start_time AS DATE)
            ) AS day_offset, COUNT(*) AS sessions
            FROM sessions
            GROUP BY day_offset
            ORDER BY day_offset
            """,
        )
        duration_quantiles = connection.execute(
            """
            SELECT
                QUANTILE_CONT(duration_seconds, 0.0) AS min,
                QUANTILE_CONT(duration_seconds, 0.25) AS p25,
                QUANTILE_CONT(duration_seconds, 0.50) AS p50,
                QUANTILE_CONT(duration_seconds, 0.75) AS p75,
                QUANTILE_CONT(duration_seconds, 0.90) AS p90,
                QUANTILE_CONT(duration_seconds, 0.95) AS p95,
                QUANTILE_CONT(duration_seconds, 0.99) AS p99,
                QUANTILE_CONT(duration_seconds, 0.999) AS p999,
                QUANTILE_CONT(duration_seconds, 1.0) AS max
            FROM sessions
            WHERE duration_seconds >= 0
            """
        ).fetchone()
        duration_columns = [item[0] for item in connection.description]
        duration_dict = dict(zip(duration_columns, duration_quantiles, strict=True))

        duplicate_summary = connection.execute(
            """
            WITH duplicate_groups AS (
                SELECT COUNT(*) AS group_size
                FROM sessions
                GROUP BY "month", "day", start_time, end_time,
                         latitude, longitude, user_id
                HAVING COUNT(*) > 1
            )
            SELECT
                COUNT(*) AS duplicate_groups,
                COALESCE(SUM(group_size - 1), 0) AS redundant_rows
            FROM duplicate_groups
            """
        ).fetchone()
        duplicate_dict = {
            "duplicate_groups": duplicate_summary[0],
            "redundant_rows": duplicate_summary[1],
        }

        exact_coordinate_pairs = connection.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT DISTINCT latitude, longitude
                FROM sessions
                WHERE latitude IS NOT NULL AND longitude IS NOT NULL
            )
            """
        ).fetchone()[0]
        user_coverage = _records(
            connection,
            """
            WITH per_user AS (
                SELECT user_id, COUNT(DISTINCT "month") AS months_present
                FROM sessions
                WHERE user_id IS NOT NULL
                GROUP BY user_id
            )
            SELECT
                COUNT(*) AS users,
                COUNT(*) FILTER (WHERE months_present > 1) AS users_in_multiple_months,
                MAX(months_present) AS max_months_per_user,
                AVG(months_present) AS average_months_per_user
            FROM per_user
            """,
        )[0]
        shared_users = _records(
            connection,
            """
            WITH user_months AS (
                SELECT DISTINCT "month", user_id
                FROM sessions
                WHERE user_id IS NOT NULL
            )
            SELECT a."month" AS month_a, b."month" AS month_b,
                   COUNT(*) AS shared_users
            FROM user_months AS a
            JOIN user_months AS b
              ON a.user_id = b.user_id AND a."month" < b."month"
            GROUP BY a."month", b."month"
            ORDER BY a."month", b."month"
            """,
        )
        top_stations = _records(
            connection,
            """
            SELECT sessions.station_id, station_latitude, station_longitude,
                   COUNT(*) AS sessions, COUNT(DISTINCT user_id) AS users
            FROM sessions
            JOIN stations USING (station_id)
            GROUP BY sessions.station_id, station_latitude, station_longitude
            ORDER BY sessions DESC, sessions.station_id
            LIMIT 20
            """,
        )

    total = summary_dict["total_sessions"]
    quality = {
        key: summary_dict.pop(key)
        for key in list(summary_dict)
        if key
        in {
            "missing_user_id",
            "missing_timestamps",
            "missing_coordinates",
            "partially_missing_coordinates",
            "coordinates_without_station",
            "negative_durations",
            "zero_durations",
            "durations_exactly_10800",
            "durations_above_10800",
            "invalid_coordinates",
            "month_or_day_mismatches",
        }
    }
    quality.update(duplicate_dict)
    quality["missing_coordinate_percent"] = (
        100 * quality["missing_coordinates"] / total if total else 0.0
    )

    report = {
        "summary": summary_dict,
        "quality": quality,
        "exact_coordinate_pairs": exact_coordinate_pairs,
        "rounded_stations": summary_dict["unique_stations"],
        "duration_seconds": duration_dict,
        "splits": split_counts,
        "months": monthly_counts,
        "source_files": source_counts,
        "start_date_day_offsets": start_date_day_offsets,
        "user_coverage": user_coverage,
        "shared_users_between_months": shared_users,
        "top_stations": top_stations,
    }
    _write_reports(report, settings.report_dir)
    return report


def _format_value(value: Any, column: str) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, int):
        if column in {"month", "month_a", "month_b", "station_id", "day_offset"}:
            return str(value)
        return f"{value:,}"
    return str(value).replace("|", "\\|")


def _markdown_table(records: list[dict], columns: list[str] | None = None) -> str:
    if not records:
        return "No rows."
    columns = columns or list(records[0])
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend(
        "| " + " | ".join(_format_value(record.get(column), column) for column in columns) + " |"
        for record in records
    )
    return "\n".join(lines)


def _write_reports(report: dict, report_dir: Path) -> None:
    with (report_dir / "audit.json").open("w", encoding="utf-8") as file:
        json.dump(
            report, file, ensure_ascii=False, indent=2, default=_json_default, allow_nan=False
        )
        file.write("\n")

    summary_rows = [{"metric": key, "value": value} for key, value in report["summary"].items()]
    quality_rows = [{"check": key, "value": value} for key, value in report["quality"].items()]
    duration_rows = [
        {"quantile": key, "seconds": value} for key, value in report["duration_seconds"].items()
    ]
    markdown = f"""# M0 data audit

## Coverage

{_markdown_table(summary_rows)}

- Exact non-null coordinate pairs: **{report["exact_coordinate_pairs"]:,}**
- Stations after coordinate rounding: **{report["rounded_stations"]:,}**

## Data quality

{_markdown_table(quality_rows)}

A station inactivity gap is not proof of equipment downtime. Session counts are a proxy for
network load because the dataset has no traffic-volume or equipment telemetry.

## Temporal splits

{_markdown_table(report["splits"])}

## Monthly coverage

{_markdown_table(report["months"])}

## Non-negative session duration

{_markdown_table(duration_rows)}

The concentration at 10,800 seconds (3 hours) may indicate right-censoring or a source-system
limit. It must be considered when selecting a duration model and interpreting errors.

## Start timestamp versus source month/date

The offset is `start_time date - source month/date`, in days. Temporal splits use the actual
`start_time`, not the less reliable source `month` and `date` fields.

{_markdown_table(report["start_date_day_offsets"])}

## User persistence

{_markdown_table([report["user_coverage"]])}

### Shared users between months

{_markdown_table(report["shared_users_between_months"])}

## Source files

{_markdown_table(report["source_files"])}

## Top 20 stations by session count

{_markdown_table(report["top_stations"])}
"""
    (report_dir / "audit.md").write_text(markdown, encoding="utf-8")

from __future__ import annotations

import gc
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from telecom_baseline.config import Settings
from telecom_baseline.sessions import discover_excel_files, normalize_sessions
from telecom_baseline.stations import attach_station_ids, make_station_table

LOGGER = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_parquet(frame: pd.DataFrame, path: Path, compression: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression=compression)
    temporary.replace(path)


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def ingest(settings: Settings, *, overwrite: bool = False) -> dict:
    source_files = discover_excel_files(settings.source_dir)
    settings.interim_dir.mkdir(parents=True, exist_ok=True)
    settings.sessions_dir.mkdir(parents=True, exist_ok=True)
    settings.stations_path.parent.mkdir(parents=True, exist_ok=True)
    settings.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    manifest_files: list[dict] = []
    session_id_start = 0

    for source_path in source_files:
        interim_path = settings.interim_dir / f"{source_path.stem}.parquet"
        if overwrite or not interim_path.exists():
            LOGGER.info("Reading %s", source_path.name)
            raw = pd.read_excel(source_path, engine="openpyxl")
            sessions = normalize_sessions(
                raw,
                source_file=source_path.name,
                session_id_start=session_id_start,
                split_boundaries=settings.split,
            )
            _write_parquet(sessions, interim_path, settings.parquet_compression)
            del raw, sessions
            gc.collect()
        else:
            LOGGER.info("Reusing %s", interim_path.name)

        row_count = pq.read_metadata(interim_path).num_rows
        manifest_files.append(
            {
                "source_file": source_path.name,
                "source_sha256": _sha256(source_path),
                "rows": row_count,
                "interim_parquet": str(interim_path.relative_to(settings.root)),
            }
        )
        session_id_start += row_count

    LOGGER.info("Building a global station table")
    with duckdb.connect() as connection:
        coordinates = connection.execute(
            f"""
            SELECT DISTINCT latitude, longitude
            FROM read_parquet({_sql_string(settings.interim_glob)})
            WHERE latitude IS NOT NULL AND longitude IS NOT NULL
            """
        ).fetchdf()
    stations = make_station_table(coordinates, settings.coordinate_decimals)
    _write_parquet(stations, settings.stations_path, settings.parquet_compression)

    for file_info in manifest_files:
        interim_path = settings.root / file_info["interim_parquet"]
        output_path = (
            settings.sessions_dir / Path(file_info["source_file"]).with_suffix(".parquet").name
        )
        sessions = pd.read_parquet(interim_path)
        sessions = attach_station_ids(sessions, stations, settings.coordinate_decimals)
        _write_parquet(sessions, output_path, settings.parquet_compression)
        file_info["processed_parquet"] = str(output_path.relative_to(settings.root))
        LOGGER.info("Wrote %s", output_path.name)

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "source_dir": str(settings.source_dir.relative_to(settings.root)),
        "coordinate_decimals": settings.coordinate_decimals,
        "split": settings.split,
        "total_rows": session_id_start,
        "station_count": len(stations),
        "files": manifest_files,
    }
    with settings.manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
        file.write("\n")

    LOGGER.info(
        "Ingestion complete: %s sessions, %s stations",
        f"{session_id_start:,}",
        f"{len(stations):,}",
    )
    return manifest

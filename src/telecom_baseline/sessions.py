from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from telecom_baseline.split import assign_split

SOURCE_COLUMNS = {
    "month": "month",
    "date": "day",
    "start time": "start_time",
    "end time": "end_time",
    "latitude": "latitude",
    "longitude": "longitude",
    "user id": "user_id",
}
FILE_DATE_PATTERN = re.compile(r"^data_(\d{1,2})\.(\d{1,2})~")


def discover_excel_files(source_dir: Path) -> list[Path]:
    files = list(source_dir.glob("*.xlsx"))
    if not files:
        raise FileNotFoundError(f"No XLSX files found in {source_dir}")

    def sort_key(path: Path) -> tuple[int, int, str]:
        match = FILE_DATE_PATTERN.match(path.name)
        if match is None:
            return (99, 99, path.name)
        month, day = (int(value) for value in match.groups())
        return (month, day, path.name)

    return sorted(files, key=sort_key)


def normalize_sessions(
    raw: pd.DataFrame,
    *,
    source_file: str,
    session_id_start: int,
    split_boundaries: dict[str, str],
) -> pd.DataFrame:
    missing = set(SOURCE_COLUMNS).difference(raw.columns)
    if missing:
        raise ValueError(f"Missing source columns in {source_file}: {sorted(missing)}")

    sessions = raw.loc[:, list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS).copy()
    sessions["month"] = pd.to_numeric(sessions["month"], errors="raise").astype("int32")
    sessions["day"] = pd.to_numeric(sessions["day"], errors="raise").astype("int16")
    sessions["start_time"] = pd.to_datetime(sessions["start_time"], errors="coerce")
    sessions["end_time"] = pd.to_datetime(sessions["end_time"], errors="coerce")
    sessions["latitude"] = pd.to_numeric(sessions["latitude"], errors="coerce").astype("float64")
    sessions["longitude"] = pd.to_numeric(sessions["longitude"], errors="coerce").astype("float64")
    sessions["user_id"] = sessions["user_id"].astype("string").str.strip().replace("", pd.NA)

    sessions.insert(
        0,
        "session_id",
        np.arange(session_id_start, session_id_start + len(sessions), dtype="int64"),
    )
    sessions["duration_seconds"] = (
        sessions["end_time"] - sessions["start_time"]
    ).dt.total_seconds()
    sessions["source_file"] = source_file
    sessions["source_row"] = np.arange(2, len(sessions) + 2, dtype="int32")
    sessions["split"] = assign_split(sessions["start_time"], split_boundaries)
    return sessions

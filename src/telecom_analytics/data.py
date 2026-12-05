"""Нормализация исходных XLSX и доступ к prepared CSV.

Здесь определяются единые имена и типы полей, правило ``station_id`` и хронологический split.
Дубликаты, нулевые длительности и расхождения служебных дат не исправляются автоматически: модуль
фиксирует исходные наблюдения, а их качество анализируется в notebook.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

SPLIT_BOUNDARIES = {
    "train_start": "2014-06-01",
    "validation_start": "2014-10-01",
    "test_start": "2014-11-01",
    "test_end": "2014-12-01",
}
SOURCE_COLUMNS = {
    "month": "month",
    "date": "day",
    "start time": "start_time",
    "end time": "end_time",
    "latitude": "latitude",
    "longitude": "longitude",
    "user id": "user_id",
}
SESSION_COLUMNS = [
    "session_id",
    "month",
    "day",
    "start_time",
    "end_time",
    "latitude",
    "longitude",
    "user_id",
    "duration_seconds",
    "split",
    "station_id",
]
SESSION_DTYPES = {
    "session_id": "int64",
    "month": "int32",
    "day": "int16",
    "latitude": "float64",
    "longitude": "float64",
    "user_id": "category",
    "duration_seconds": "float64",
    "split": "category",
    "station_id": "Int32",
}
DATE_COLUMNS = ("start_time", "end_time")
FILE_DATE_PATTERN = re.compile(r"^data_(\d{1,2})\.(\d{1,2})~")


def assign_split(start_times: pd.Series) -> pd.Series:
    """Назначает split по ``start_time`` с полуоткрытыми границами месяцев.

    Июнь–сентябрь становится ``train``, октябрь - ``validation``, ноябрь - ``test``. Все остальные
    и некорректные даты получают ``out_of_scope``. Правая граница каждого интервала не включается,
    поэтому сессия 1 октября никогда не попадает в train.

    Args:
        start_times: Серия дат или значений, которые pandas может преобразовать в datetime.

    Returns:
        String Series с исходным индексом и меткой split для каждой позиции.
    """
    train_start = pd.Timestamp(SPLIT_BOUNDARIES["train_start"])
    validation_start = pd.Timestamp(SPLIT_BOUNDARIES["validation_start"])
    test_start = pd.Timestamp(SPLIT_BOUNDARIES["test_start"])
    test_end = pd.Timestamp(SPLIT_BOUNDARIES["test_end"])
    timestamps = pd.to_datetime(start_times, errors="coerce")

    result = pd.Series("out_of_scope", index=timestamps.index, dtype="string")
    result.loc[(timestamps >= train_start) & (timestamps < validation_start)] = "train"
    result.loc[(timestamps >= validation_start) & (timestamps < test_start)] = "validation"
    result.loc[(timestamps >= test_start) & (timestamps < test_end)] = "test"
    return result


def make_station_table(coordinates: pd.DataFrame, decimals: int = 6) -> pd.DataFrame:
    """Создаёт справочник станций из уникальных округлённых координат.

    Координаты сначала округляются до ``decimals`` знаков, затем сортируются по широте и долготе.
    ``station_id`` - последовательный номер в этом порядке. Он детерминирован для одинакового набора
    координат, но не является внешним постоянным идентификатором оборудования.

    Строки без широты или долготы исключаются из справочника, а не образуют отдельную станцию.
    """
    stations = coordinates.loc[:, ["latitude", "longitude"]].dropna().copy()
    stations = stations.round(decimals).drop_duplicates()
    stations = stations.rename(
        columns={"latitude": "station_latitude", "longitude": "station_longitude"}
    )
    stations = stations.sort_values(
        ["station_latitude", "station_longitude"], kind="stable"
    ).reset_index(drop=True)
    stations.insert(0, "station_id", np.arange(len(stations), dtype="int32"))
    return stations


def attach_station_ids(
    sessions: pd.DataFrame, stations: pd.DataFrame, decimals: int = 6
) -> pd.DataFrame:
    """Присоединяет ``station_id`` к сессиям по округлённым координатам.

    Используется left join many-to-one против результата :func:`make_station_table`. Сессии без
    координат или без совпадения в справочнике получают ``station_id = NA`` типа ``Int32``.
    Временные служебные столбцы округления удаляются, а исходные координаты сохраняются без
    изменений.
    """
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


def normalize_sessions(raw: pd.DataFrame, session_id_start: int = 0) -> pd.DataFrame:
    """Преобразует один исходный XLSX-DataFrame к общей схеме сессий.

    Функция нормализует имена и типы, очищает ``user_id`` от пробелов, создаёт последовательный
    ``session_id`` начиная с ``session_id_start``, вычисляет ``duration_seconds`` и назначает split.
    Некорректные даты и координаты становятся NaT/NaN. Дубликаты, отрицательные длительности и
    строки ``out_of_scope`` остаются: по одной схеме источника нельзя признать их ошибками.

    Args:
        raw: DataFrame с исходными именами столбцов из ``SOURCE_COLUMNS``.
        session_id_start: Первый идентификатор; используется для нумерации нескольких файлов.

    Returns:
        Новый DataFrame с нормализованными исходными полями и вычисленными
        ``session_id/duration_seconds/split``. ``station_id`` добавляется позже отдельным вызовом
        :func:`attach_station_ids`.

    Raises:
        ValueError: Если обязательный исходный столбец отсутствует. Числовые ``month/day`` при
            невозможности преобразования также вызывают ошибку.
    """
    missing = set(SOURCE_COLUMNS).difference(raw.columns)
    if missing:
        raise ValueError(f"Missing source columns: {sorted(missing)}")

    sessions = raw.loc[:, list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS).copy()
    sessions["month"] = pd.to_numeric(sessions["month"], errors="raise").astype("int32")
    sessions["day"] = pd.to_numeric(sessions["day"], errors="raise").astype("int16")
    sessions["start_time"] = pd.to_datetime(sessions["start_time"], errors="coerce")
    sessions["end_time"] = pd.to_datetime(sessions["end_time"], errors="coerce")
    sessions["latitude"] = pd.to_numeric(sessions["latitude"], errors="coerce")
    sessions["longitude"] = pd.to_numeric(sessions["longitude"], errors="coerce")
    sessions["user_id"] = sessions["user_id"].astype("string").str.strip().replace("", pd.NA)
    sessions.insert(
        0,
        "session_id",
        np.arange(session_id_start, session_id_start + len(sessions), dtype="int64"),
    )
    sessions["duration_seconds"] = (
        sessions["end_time"] - sessions["start_time"]
    ).dt.total_seconds()
    sessions["split"] = assign_split(sessions["start_time"])
    return sessions


def _excel_files(source_dir: Path) -> list[Path]:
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


def _write_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, date_format="%Y-%m-%d %H:%M:%S")
    temporary.replace(path)


def prepare_sessions(source_dir: Path, data_dir: Path) -> None:
    """Объединяет все XLSX каталога и записывает ``sessions.csv`` и ``stations.csv``.

    Каждый CSV сначала записывается во временный файл, а затем атомарно заменяет прежнюю версию;
    общей транзакции для пары файлов нет.

    Порядок файлов определяется датой в имени ``data_M.D~...xlsx``; сквозная нумерация сохраняет
    уникальность ``session_id``. Станции строятся после объединения всех строк, поэтому одинаковые
    округлённые координаты получают один идентификатор во всех файлах.

    Сама функция перезаписывает prepared CSV при каждом вызове. Notebook вызывает её только при
    ``REBUILD=True`` или отсутствии именно ``sessions.csv``. ``stations.csv`` notebook читает
    отдельно: его отсутствие не запускает пересборку и приводит к ошибке чтения справочника.

    Args:
        source_dir: Каталог с исходными ``.xlsx``.
        data_dir: Каталог prepared CSV; создаётся при необходимости.

    Raises:
        FileNotFoundError: Если в ``source_dir`` нет XLSX-файлов.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    session_id_start = 0
    for source_path in _excel_files(source_dir):
        raw = pd.read_excel(source_path, engine="openpyxl")
        part = normalize_sessions(raw, session_id_start=session_id_start)
        parts.append(part)
        session_id_start += len(part)

    sessions = pd.concat(parts, ignore_index=True)
    stations = make_station_table(sessions.loc[:, ["latitude", "longitude"]])
    sessions = attach_station_ids(sessions, stations)
    _write_csv(sessions.loc[:, SESSION_COLUMNS], data_dir / "sessions.csv")
    _write_csv(stations, data_dir / "stations.csv")


def load_sessions(data_dir: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Читает ``sessions.csv`` с восстановлением dtypes и datetime-полей.

    Args:
        data_dir: Каталог, содержащий подготовленный ``sessions.csv``.
        columns: Необязательный список столбцов для чтения. Ограничение столбцов снижает расход
            памяти; по умолчанию читаются все доступные поля.

    Returns:
        DataFrame с категориальными ``user_id/split``, nullable ``station_id`` и распознанными
        ``start_time/end_time``.

    Raises:
        FileNotFoundError: Если prepared CSV отсутствует и нужно вызвать :func:`prepare_sessions`.
        ValueError: Если запрошен несуществующий столбец.
    """
    path = data_dir / "sessions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Prepared data not found: {path}; run prepare_sessions first")

    available = pd.read_csv(path, nrows=0).columns.tolist()
    selected = available if columns is None else columns
    missing = set(selected).difference(available)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    dtypes = {column: SESSION_DTYPES[column] for column in selected if column in SESSION_DTYPES}
    date_columns = [column for column in selected if column in DATE_COLUMNS]
    return pd.read_csv(path, usecols=selected, dtype=dtypes, parse_dates=date_columns)

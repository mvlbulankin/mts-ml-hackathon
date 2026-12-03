from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Settings:
    root: Path
    source_dir: Path
    interim_dir: Path
    sessions_dir: Path
    stations_path: Path
    manifest_path: Path
    report_dir: Path
    coordinate_decimals: int
    parquet_compression: str
    split: dict[str, str]
    seed: int

    @property
    def sessions_glob(self) -> str:
        return str(self.sessions_dir / "*.parquet")

    @property
    def interim_glob(self) -> str:
        return str(self.interim_dir / "*.parquet")


def load_settings(path: str | Path) -> Settings:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as file:
        payload = yaml.safe_load(file)

    root = config_path.parent.parent
    paths = payload["paths"]
    processing = payload["processing"]

    def resolve(key: str) -> Path:
        value = Path(paths[key])
        return value if value.is_absolute() else root / value

    return Settings(
        root=root,
        source_dir=resolve("source_dir"),
        interim_dir=resolve("interim_dir"),
        sessions_dir=resolve("sessions_dir"),
        stations_path=resolve("stations_path"),
        manifest_path=resolve("manifest_path"),
        report_dir=resolve("report_dir"),
        coordinate_decimals=processing["coordinate_decimals"],
        parquet_compression=processing["parquet_compression"],
        split=payload["split"],
        seed=payload["seed"],
    )

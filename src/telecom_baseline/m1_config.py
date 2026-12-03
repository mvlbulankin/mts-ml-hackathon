from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from telecom_baseline.config import Settings, load_settings


@dataclass(frozen=True)
class M1Settings:
    root: Path
    m0: Settings
    report_dir: Path
    prediction_dir: Path
    target_dir: Path
    top_k: int
    seasonal_lag_hours: int
    min_clusters: int
    max_clusters: int
    n_init: int
    max_speed_kmh: float
    min_distance_km: float
    station_gap_quantile: float
    min_alert_gap_seconds: int

    def ensure_directories(self) -> None:
        for path in (self.report_dir, self.prediction_dir, self.target_dir):
            path.mkdir(parents=True, exist_ok=True)


def load_m1_settings(path: str | Path) -> M1Settings:
    config_path = Path(path).resolve()
    with config_path.open(encoding="utf-8") as file:
        payload = yaml.safe_load(file)

    root = config_path.parent.parent
    paths = payload["paths"]
    next_station = payload["next_station"]
    station_load = payload["station_load"]
    clustering = payload["clustering"]
    movement = payload["movement_anomalies"]
    inactivity = payload["inactivity"]

    def resolve(value: str) -> Path:
        path_value = Path(value)
        return path_value if path_value.is_absolute() else root / path_value

    m0_config = resolve(payload["m0_config"])
    return M1Settings(
        root=root,
        m0=load_settings(m0_config),
        report_dir=resolve(paths["report_dir"]),
        prediction_dir=resolve(paths["prediction_dir"]),
        target_dir=resolve(paths["target_dir"]),
        top_k=next_station["top_k"],
        seasonal_lag_hours=station_load["seasonal_lag_hours"],
        min_clusters=clustering["min_clusters"],
        max_clusters=clustering["max_clusters"],
        n_init=clustering["n_init"],
        max_speed_kmh=movement["max_speed_kmh"],
        min_distance_km=movement["min_distance_km"],
        station_gap_quantile=inactivity["station_gap_quantile"],
        min_alert_gap_seconds=inactivity["min_alert_gap_seconds"],
    )

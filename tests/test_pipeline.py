from pathlib import Path

import pandas as pd
import yaml

from telecom_baseline.audit import audit
from telecom_baseline.config import load_settings
from telecom_baseline.ingest import ingest


def _write_config(root: Path) -> Path:
    config = {
        "seed": 42,
        "paths": {
            "source_dir": "raw",
            "interim_dir": "data/interim",
            "sessions_dir": "data/processed",
            "stations_path": "data/stations.parquet",
            "manifest_path": "data/manifest.json",
            "report_dir": "artifacts/audit",
        },
        "processing": {"coordinate_decimals": 6, "parquet_compression": "zstd"},
        "split": {
            "train_start": "2014-06-01",
            "validation_start": "2014-10-01",
            "test_start": "2014-11-01",
            "test_end": "2014-12-01",
        },
    }
    config_path = root / "configs" / "m0.yaml"
    config_path.parent.mkdir()
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return config_path


def test_tiny_excel_runs_through_ingest_and_audit(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame(
        {
            "month": [201406, 201406, 201410],
            "date": [1, 1, 1],
            "start time": pd.to_datetime(
                ["2014-06-01 10:00:00", "2014-06-01 11:00:00", "2014-10-01 09:00:00"]
            ),
            "end time": pd.to_datetime(
                ["2014-06-01 10:01:00", "2014-06-01 11:02:00", "2014-10-01 09:03:00"]
            ),
            "latitude": [31.2, 31.2, None],
            "longitude": [121.5, 121.5, None],
            "user id": ["user-a", "user-a", "user-b"],
        }
    ).to_excel(raw_dir / "data_6.1~6.15.xlsx", index=False)

    settings = load_settings(config_path)
    manifest = ingest(settings)
    report = audit(settings)

    assert manifest["total_rows"] == 3
    assert manifest["station_count"] == 1
    assert report["summary"]["total_sessions"] == 3
    assert report["summary"]["unique_users"] == 2
    assert report["quality"]["missing_coordinates"] == 1
    assert [row["split"] for row in report["splits"]] == ["train", "validation"]
    assert (tmp_path / "artifacts" / "audit" / "audit.md").exists()

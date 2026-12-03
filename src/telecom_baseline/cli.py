from __future__ import annotations

import argparse
import json
import logging

from telecom_baseline.audit import audit
from telecom_baseline.config import load_settings
from telecom_baseline.ingest import ingest


def main() -> None:
    parser = argparse.ArgumentParser(description="M0 telecom data preparation and audit")
    parser.add_argument("command", choices=["ingest", "audit", "all"])
    parser.add_argument("--config", default="configs/m0.yaml")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-read XLSX files instead of reusing intermediate Parquet files",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = load_settings(args.config)

    if args.command in {"ingest", "all"}:
        ingest(settings, overwrite=args.overwrite)
    if args.command in {"audit", "all"}:
        report = audit(settings)
        print(json.dumps(report["summary"], indent=2, default=str))
        print(f"Audit report: {settings.report_dir / 'audit.md'}")

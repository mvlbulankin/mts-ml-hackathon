from __future__ import annotations

import argparse
import logging
from collections.abc import Callable

from telecom_baseline.clustering_baseline import run_user_clustering
from telecom_baseline.duration_baseline import run_duration_baseline
from telecom_baseline.evaluation import write_json
from telecom_baseline.inactivity_baseline import run_inactivity_baseline
from telecom_baseline.load_baseline import run_load_baseline
from telecom_baseline.m1_config import M1Settings, load_m1_settings
from telecom_baseline.movement_baseline import run_movement_baseline
from telecom_baseline.next_station_baseline import run_next_station_baseline

RUNNERS: dict[str, Callable[[M1Settings], dict]] = {
    "duration": run_duration_baseline,
    "next_station": run_next_station_baseline,
    "load": run_load_baseline,
    "clustering": run_user_clustering,
    "movement": run_movement_baseline,
    "inactivity": run_inactivity_baseline,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="M1 transparent telecom baselines")
    parser.add_argument("command", choices=["all", *RUNNERS])
    parser.add_argument("--config", default="configs/m1.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = load_m1_settings(args.config)
    settings.ensure_directories()
    commands = list(RUNNERS) if args.command == "all" else [args.command]
    summary = {}
    for command in commands:
        logging.info("Starting M1 task: %s", command)
        result = RUNNERS[command](settings)
        summary[command] = result.get("metrics", result)
    if args.command == "all":
        write_json(summary, settings.report_dir / "summary.json")
    logging.info("M1 task(s) complete: %s", ", ".join(commands))

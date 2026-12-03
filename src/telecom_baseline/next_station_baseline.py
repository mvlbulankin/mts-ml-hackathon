from __future__ import annotations

import logging

import duckdb
import numpy as np
import pandas as pd

from telecom_baseline.evaluation import ranking_metrics, sql_string, write_json
from telecom_baseline.m1_config import M1Settings

LOGGER = logging.getLogger(__name__)


def build_candidate_map(
    transitions: pd.DataFrame, top_k: int
) -> tuple[dict[int, list[int]], list[int]]:
    global_frame = (
        transitions.groupby("next_station_id", as_index=False)["transition_count"]
        .sum()
        .sort_values(
            ["transition_count", "next_station_id"],
            ascending=[False, True],
            kind="stable",
        )
    )
    global_candidates = [int(value) for value in global_frame["next_station_id"][:top_k]]

    candidate_map: dict[int, list[int]] = {}
    ordered = transitions.sort_values(
        ["current_station_id", "transition_count", "next_station_id"],
        ascending=[True, False, True],
        kind="stable",
    )
    for current_station_id, group in ordered.groupby("current_station_id", sort=False):
        candidates: list[int] = []
        for value in group["next_station_id"]:
            station_id = int(value)
            if station_id not in candidates:
                candidates.append(station_id)
            if len(candidates) == top_k:
                break
        for station_id in global_candidates:
            if station_id not in candidates:
                candidates.append(station_id)
            if len(candidates) == top_k:
                break
        candidate_map[int(current_station_id)] = candidates[:top_k]
    return candidate_map, global_candidates


def prediction_matrix(
    station_ids: np.ndarray, candidate_map: dict[int, list[int]], default: list[int], top_k: int
) -> np.ndarray:
    rows = []
    for station_id in station_ids:
        row = candidate_map.get(int(station_id), default)[:top_k]
        rows.append(row + [-1] * (top_k - len(row)))
    return np.asarray(rows, dtype="int32")


def run_next_station_baseline(settings: M1Settings) -> dict:
    settings.ensure_directories()
    targets_path = settings.target_dir / "next_station_targets.parquet"
    transitions_path = settings.target_dir / "next_station_transition_counts.parquet"
    with duckdb.connect() as connection:
        connection.execute(
            "CREATE VIEW sessions AS SELECT * FROM read_parquet("
            f"{sql_string(settings.m0.sessions_glob)})"
        )
        connection.execute(
            f"""
            COPY (
                WITH ordered AS (
                    SELECT session_id, user_id, station_id, split,
                           LEAD(station_id) OVER (
                               PARTITION BY user_id ORDER BY start_time, session_id
                           ) AS next_station_id,
                           LEAD(split) OVER (
                               PARTITION BY user_id ORDER BY start_time, session_id
                           ) AS next_split
                    FROM sessions
                    WHERE station_id IS NOT NULL AND user_id IS NOT NULL
                )
                SELECT session_id, station_id AS current_station_id,
                       next_station_id, split
                FROM ordered
                WHERE next_station_id IS NOT NULL
                  AND split = next_split
                  AND split IN ('train', 'validation', 'test')
            ) TO {sql_string(targets_path)} (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )
        connection.execute(
            f"CREATE VIEW targets AS SELECT * FROM read_parquet({sql_string(targets_path)})"
        )
        transitions = connection.execute(
            """
            SELECT current_station_id, next_station_id, COUNT(*) AS transition_count
            FROM targets
            WHERE split = 'train'
            GROUP BY current_station_id, next_station_id
            """
        ).fetchdf()
        evaluation = connection.execute(
            """
            SELECT session_id, current_station_id, next_station_id, split
            FROM targets WHERE split IN ('validation', 'test') ORDER BY session_id
            """
        ).fetchdf()

    transitions.to_parquet(transitions_path, index=False, compression="zstd")
    candidate_map, global_candidates = build_candidate_map(transitions, settings.top_k)
    persistence_map = {
        int(station_id): [int(station_id)]
        + [value for value in global_candidates if value != int(station_id)]
        for station_id in evaluation["current_station_id"].unique()
    }
    global_row = (global_candidates + [-1] * settings.top_k)[: settings.top_k]
    reports = {}
    prediction_parts = []
    for split, group in evaluation.groupby("split", sort=True):
        target = group["next_station_id"].to_numpy(dtype="int32")
        current = group["current_station_id"].to_numpy(dtype="int32")
        transition_matrix = prediction_matrix(
            current, candidate_map, global_candidates, settings.top_k
        )
        persistence_matrix = prediction_matrix(
            current, persistence_map, global_candidates, settings.top_k
        )
        global_matrix = np.tile(np.asarray(global_row, dtype="int32"), (len(group), 1))
        change_mask = current != target
        changes_only = (
            ranking_metrics(target[change_mask], transition_matrix[change_mask])
            if change_mask.any()
            else None
        )
        reports[split] = {
            "station_transition": ranking_metrics(target, transition_matrix),
            "station_transition_changes_only": changes_only,
            "same_station_target_ratio": float((~change_mask).mean()),
            "global_popularity": ranking_metrics(target, global_matrix),
            "persistence": ranking_metrics(target, persistence_matrix),
            "station_specific_coverage": float(
                np.mean([int(value) in candidate_map for value in current])
            ),
        }
        split_predictions = group.loc[:, ["session_id", "split", "next_station_id"]].copy()
        for rank in range(settings.top_k):
            split_predictions[f"predicted_station_{rank + 1}"] = transition_matrix[:, rank]
        prediction_parts.append(split_predictions)

    pd.concat(prediction_parts, ignore_index=True).to_parquet(
        settings.prediction_dir / "next_station.parquet", index=False, compression="zstd"
    )
    report = {
        "method": "train current-station transition frequencies with global popularity fallback",
        "top_k": settings.top_k,
        "global_candidates": global_candidates,
        "train_transitions": int(transitions["transition_count"].sum()),
        "metrics": reports,
    }
    write_json(report, settings.report_dir / "next_station.json")
    LOGGER.info("Next-station baseline: %s", reports)
    return report

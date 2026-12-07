from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from telecom_baseline.baselines import movement_baseline, next_station_baseline
from telecom_baseline.duration_ml import duration_ml_experiment
from telecom_baseline.inactivity_contracts import inactivity_gap_contracts
from telecom_baseline.rolling_validation import _experiment_metric_rows
from telecom_baseline.station_load_ml import station_load_ml_experiment

FINAL_WINDOW = {
    "window": "november",
    "train_start": "2014-06-01",
    "validation_start": "2014-11-01",
    "validation_end": "2014-12-01",
}


def _final_sessions(sessions: pd.DataFrame) -> pd.DataFrame:
    train_start = pd.Timestamp(FINAL_WINDOW["train_start"])
    validation_start = pd.Timestamp(FINAL_WINDOW["validation_start"])
    validation_end = pd.Timestamp(FINAL_WINDOW["validation_end"])
    scoped = sessions.loc[
        (sessions["start_time"] >= train_start) & (sessions["start_time"] < validation_end)
    ].copy()
    scoped["split"] = np.where(scoped["start_time"] < validation_start, "train", "validation")
    return scoped


def final_november_evaluation(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    seed: int = 42,
    iterations: int = 100,
) -> tuple[pd.DataFrame, dict]:
    """Выполняет одну финальную оценку зафиксированных решений на November."""
    final_sessions = _final_sessions(sessions)
    metric_rows = []

    duration_predictions, duration_report = duration_ml_experiment(
        final_sessions, seed=seed, iterations=iterations, train_end=FINAL_WINDOW["validation_start"]
    )
    metric_rows.extend(
        _experiment_metric_rows(
            task="duration",
            window=FINAL_WINDOW,
            report=duration_report,
            grouped_sections=[("errors_by_user_activity", "user_activity_")],
        )
    )
    del duration_predictions, duration_report
    gc.collect()

    load_predictions, load_report = station_load_ml_experiment(
        final_sessions,
        stations,
        seed=seed,
        iterations=iterations,
        validation_start=FINAL_WINDOW["validation_start"],
        validation_end=FINAL_WINDOW["validation_end"],
    )
    metric_rows.extend(
        _experiment_metric_rows(
            task="station_load",
            window=FINAL_WINDOW,
            report=load_report,
            grouped_sections=[
                ("errors_by_activity", ""),
                ("errors_by_station_popularity", "station_popularity_"),
            ],
        )
    )
    del load_predictions, load_report
    gc.collect()

    next_predictions, next_report = next_station_baseline(final_sessions, top_k=5)
    del next_predictions

    inactivity_outputs, inactivity_report = inactivity_gap_contracts(
        final_sessions,
        stations,
        validation_start=FINAL_WINDOW["validation_start"],
        validation_end=FINAL_WINDOW["validation_end"],
    )
    del inactivity_outputs

    movement_anomalies, movement_report = movement_baseline(final_sessions)
    del movement_anomalies, final_sessions
    gc.collect()

    report = {
        "method": "single final November evaluation after rolling-origin model selection",
        "evaluation_start": FINAL_WINDOW["validation_start"],
        "evaluation_end": FINAL_WINDOW["validation_end"],
        "november_evaluation_count": 1,
        "november_test_used": True,
        "seed": seed,
        "iterations": iterations,
        "feature_selection_frozen": True,
        "decisions": {"duration": "catboost", "station_load": "catboost"},
        "next_station": {
            "selected_method": "transition/persistence",
            "ml_evaluated": False,
            "reason": (
                "The change ranker improved real changes but degraded overall validation "
                "metrics. The two-stage model did not improve the October Top-5 either."
            ),
            "metrics": next_report["metrics"]["validation"],
        },
        "inactivity": inactivity_report,
        "movement": {
            "metrics": movement_report["metrics"]["validation"],
            "precision_recall_reported": False,
            "limitation": (
                "Physical-rule alerts remain unlabeled candidates; no precision/recall or "
                "root-cause claim is made."
            ),
        },
        "clustering": {
            "final_test_metric": False,
            "reason": (
                "Cluster stability was assessed on adjacent train/validation months; "
                "there is no predictive clustering metric for the final test."
            ),
        },
    }
    return pd.DataFrame(metric_rows), report

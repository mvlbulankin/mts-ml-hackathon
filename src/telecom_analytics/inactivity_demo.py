"""Контролируемая демонстрация сигналов наблюдаемой неактивности.

Сценарий скрывает сессии одной станции только внутри October validation и сравнивает результат с
исходным рядом. Все сигналы и эпизоды вычисляет существующий :func:`inactivity_gap_contracts`:
новых порогов, алгоритмов и утверждений о причинах технических инцидентов здесь нет.
"""

from __future__ import annotations

import pandas as pd

from telecom_analytics.data import SPLIT_BOUNDARIES
from telecom_analytics.inactivity_contracts import inactivity_gap_contracts

CONTROL = "control"
HIDDEN_SESSIONS = "hidden_sessions"


def _current_summary(current: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    window = current.loc[current["hour_start"].between(start, end, inclusive="left")]
    alerts = int(window["is_long_observed_inactivity"].sum())
    return {
        "rows": int(len(window)),
        "alert_hours": alerts,
        "alert_rate": alerts / len(window) if len(window) else 0.0,
    }


def inactivity_scenario(
    sessions: pd.DataFrame,
    stations: pd.DataFrame,
    *,
    station_id: int,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Сравнивает исходный ряд и копию со скрытыми сессиями станции.

    Сессии скрываются на полуоткрытом интервале ``[start, end)``. Текущие интервалы и эпизоды
    дополнительно содержат два часа контекста до ``start`` и до трёх часов после ``end``,
    ограниченные October. Оба варианта используют один и тот же train-порог и публичный контракт
    неактивности.

    Args:
        sessions: Train/validation-сессии со ``session_id/station_id/start_time/split``.
        stations: Справочник станций; для сценария выбирается одна строка ``station_id``.
        station_id: Станция, сессии которой скрываются в копии.
        start: Начало скрытия, включая полный час.
        end: Конец скрытия, не включая этот час.

    Returns:
        Пару ``(outputs, report)``. Оба DataFrame в outputs имеют столбец ``scenario`` со значениями
        ``control`` и ``hidden_sessions``. Report содержит число скрытых сессий, почасовые сигналы,
        первый сигнал, отсутствующий в контроле, и его задержку. Это синтетический пример, а не
        размеченный инцидент и не оценка precision/recall.

    Raises:
        ValueError: Если границы не являются полными часами внутри October или станция неизвестна.
    """
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    validation_start = pd.Timestamp(SPLIT_BOUNDARIES["validation_start"])
    test_start = pd.Timestamp(SPLIT_BOUNDARIES["test_start"])
    if not validation_start <= start < end <= test_start:
        raise ValueError("Inactivity scenario window must be inside October validation")
    if start != start.floor("h") or end != end.floor("h"):
        raise ValueError("Inactivity scenario boundaries must be whole hours")

    station = stations.loc[stations["station_id"].eq(station_id)].copy()
    if station.empty:
        raise ValueError(f"Unknown station_id: {station_id}")
    hidden = sessions["station_id"].eq(station_id) & sessions["start_time"].between(
        start, end, inclusive="left"
    )
    changed_sessions = sessions.loc[~hidden].copy()

    observation_start = max(validation_start, start - pd.Timedelta(hours=2))
    observation_end = min(test_start, end + pd.Timedelta(hours=3))
    control_outputs, control_report = inactivity_gap_contracts(
        sessions,
        station,
        validation_start=observation_start,
        validation_end=observation_end,
    )
    changed_outputs, changed_report = inactivity_gap_contracts(
        changed_sessions,
        station,
        validation_start=observation_start,
        validation_end=observation_end,
    )
    if control_report["current"]["global_fallback_threshold_seconds"] != changed_report[
        "current"
    ]["global_fallback_threshold_seconds"]:
        raise RuntimeError("Train thresholds changed between inactivity scenarios")

    control_current = control_outputs["current_intervals"].assign(scenario=CONTROL)
    changed_current = changed_outputs["current_intervals"].assign(scenario=HIDDEN_SESSIONS)
    control_flags = control_current.set_index("hour_start")["is_long_observed_inactivity"]
    changed_flags = changed_current.set_index("hour_start")["is_long_observed_inactivity"]
    new_flags = changed_flags & ~control_flags
    in_hidden_window = new_flags.index.to_series().between(start, end, inclusive="left")
    new_signal_hours = new_flags.index[new_flags & in_hidden_window.to_numpy()]
    first_new_signal = new_signal_hours.min() if len(new_signal_hours) else None

    current = pd.concat([control_current, changed_current], ignore_index=True)
    episodes = pd.concat(
        [
            control_outputs["signal_episodes"].assign(scenario=CONTROL),
            changed_outputs["signal_episodes"].assign(scenario=HIDDEN_SESSIONS),
        ],
        ignore_index=True,
    )
    report = {
        "method": "hidden sessions on October using the canonical observed-inactivity contract",
        "station_id": int(station_id),
        "hidden_start": start.isoformat(),
        "hidden_end": end.isoformat(),
        "observation_start": observation_start.isoformat(),
        "observation_end": observation_end.isoformat(),
        "removed_sessions": int(hidden.sum()),
        "control": _current_summary(control_current, start, end),
        "scenario": _current_summary(changed_current, start, end),
        "new_alert_hours": int(len(new_signal_hours)),
        "first_new_signal_hour": first_new_signal.isoformat() if first_new_signal else None,
        "delay_minutes": (
            (first_new_signal - start).total_seconds() / 60 if first_new_signal else None
        ),
        "november_test_used": bool(
            control_report["november_test_used"] or changed_report["november_test_used"]
        ),
        "precision_recall_reported": False,
        "limitation": (
            "Sessions are hidden synthetically. The result demonstrates observed-inactivity "
            "signals, not a confirmed incident, root cause, or network-wide precision/recall."
        ),
    }
    return {"current_intervals": current, "signal_episodes": episodes}, report

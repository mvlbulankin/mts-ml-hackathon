import numpy as np
import pandas as pd
import pytest

from telecom_analytics.uncertainty import paired_cluster_bootstrap_deltas


def make_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2"],
            "actual": [1.0, 2.0, 3.0, 4.0],
            "candidate": [1.0, 2.0, 3.0, 4.0],
            "baseline": [2.0, 3.0, 4.0, 5.0],
        }
    )


def test_cluster_bootstrap_delta_is_paired_and_deterministic() -> None:
    predictions = make_predictions()
    kwargs = {
        "target_col": "actual",
        "candidate_col": "candidate",
        "baseline_columns": {"baseline": "baseline"},
        "cluster_col": "user_id",
        "metrics": ("mae", "rmse", "wape"),
        "n_bootstrap": 200,
        "seed": 17,
    }

    first = paired_cluster_bootstrap_deltas(predictions, **kwargs)
    second = paired_cluster_bootstrap_deltas(predictions, **kwargs)

    pd.testing.assert_frame_equal(first, second)
    assert set(first["metric"]) == {"mae", "rmse", "wape"}
    assert first["rows"].eq(4).all()
    assert first["clusters"].eq(2).all()
    assert first["improvement_supported"].all()
    assert first["ci_upper"].lt(0).all()
    deltas = first.set_index("metric")["delta_candidate_minus_baseline"]
    assert deltas["mae"] == pytest.approx(-1.0)
    assert deltas["rmse"] == pytest.approx(-1.0)
    assert deltas["wape"] == pytest.approx(-0.4)


def test_zero_baseline_and_non_finite_rows_use_common_complete_cases() -> None:
    predictions = pd.DataFrame(
        {
            "station_id": [1, 1, 2, 2],
            "actual": [1.0, 2.0, 3.0, np.nan],
            "candidate": [1.0, 2.0, 2.0, 3.0],
        }
    )

    result = paired_cluster_bootstrap_deltas(
        predictions,
        target_col="actual",
        candidate_col="candidate",
        baseline_columns={"zero": None},
        cluster_col="station_id",
        metrics=("mae", "rmse", "wape"),
        n_bootstrap=100,
        seed=4,
    )

    assert result["rows"].eq(3).all()
    assert result["clusters"].eq(2).all()
    finite_values = result[["candidate_value", "baseline_value", "ci_lower", "ci_upper"]]
    assert np.isfinite(finite_values).all().all()


def test_missing_cluster_ids_are_treated_as_separate_rows() -> None:
    predictions = make_predictions()
    predictions["user_id"] = None

    result = paired_cluster_bootstrap_deltas(
        predictions,
        target_col="actual",
        candidate_col="candidate",
        baseline_columns={"baseline": "baseline"},
        cluster_col="user_id",
        n_bootstrap=100,
    )

    assert result["clusters"].eq(len(predictions)).all()


def test_cluster_bootstrap_requires_at_least_twenty_replicates() -> None:
    predictions = make_predictions()
    kwargs = {
        "target_col": "actual",
        "candidate_col": "candidate",
        "baseline_columns": {"baseline": "baseline"},
        "cluster_col": "user_id",
    }
    for n_bootstrap in (1, 19):
        with pytest.raises(ValueError, match="at least 20"):
            paired_cluster_bootstrap_deltas(
                predictions, n_bootstrap=n_bootstrap, **kwargs
            )

    result = paired_cluster_bootstrap_deltas(predictions, n_bootstrap=20, **kwargs)
    assert result["bootstrap_replicates"].eq(20).all()


def test_cluster_bootstrap_rejects_invalid_inputs() -> None:
    predictions = make_predictions()
    with pytest.raises(ValueError, match="At least two clusters"):
        paired_cluster_bootstrap_deltas(
            predictions.assign(user_id="one-user"),
            target_col="actual",
            candidate_col="candidate",
            baseline_columns={"baseline": "baseline"},
            cluster_col="user_id",
            n_bootstrap=100,
        )

    with pytest.raises(ValueError, match="n_bootstrap"):
        paired_cluster_bootstrap_deltas(
            predictions,
            target_col="actual",
            candidate_col="candidate",
            baseline_columns={"baseline": "baseline"},
            cluster_col="user_id",
            n_bootstrap=0,
        )

import numpy as np

from telecom_baseline.evaluation import ranking_metrics, regression_metrics


def test_regression_metrics() -> None:
    metrics = regression_metrics(
        np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 1.0]), include_wape=True
    )

    assert metrics["rows"] == 3
    assert metrics["mae"] == 1.0
    assert np.isclose(metrics["rmse"], np.sqrt(5 / 3))
    assert np.isclose(metrics["wape"], 0.5)


def test_ranking_metrics_include_reciprocal_rank() -> None:
    metrics = ranking_metrics(
        np.array([10, 20, 30]),
        np.array([[10, 11, 12], [21, 20, 22], [31, 32, 33]]),
    )

    assert metrics["top_1_accuracy"] == 1 / 3
    assert metrics["top_3_accuracy"] == 2 / 3
    assert np.isclose(metrics["mrr"], 0.5)

import pandas as pd
import pytest

from telecom_baseline.split import assign_split

BOUNDARIES = {
    "train_start": "2014-06-01",
    "validation_start": "2014-10-01",
    "test_start": "2014-11-01",
    "test_end": "2014-12-01",
}


def test_split_boundaries_are_exclusive() -> None:
    timestamps = pd.Series(
        pd.to_datetime(
            [
                "2014-05-31 23:59:59",
                "2014-06-01 00:00:00",
                "2014-09-30 23:59:59",
                "2014-10-01 00:00:00",
                "2014-11-01 00:00:00",
                "2014-12-01 00:00:00",
            ]
        )
    )

    assert assign_split(timestamps, BOUNDARIES).tolist() == [
        "out_of_scope",
        "train",
        "train",
        "validation",
        "test",
        "out_of_scope",
    ]


def test_invalid_boundaries_are_rejected() -> None:
    invalid = {**BOUNDARIES, "validation_start": "2014-05-01"}
    with pytest.raises(ValueError, match="Expected train"):
        assign_split(pd.Series(pd.to_datetime(["2014-06-01"])), invalid)

import pandas as pd

from telecom_analytics.data import assign_split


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

    assert assign_split(timestamps).tolist() == [
        "out_of_scope",
        "train",
        "train",
        "validation",
        "test",
        "out_of_scope",
    ]

from __future__ import annotations

import pandas as pd


def assign_split(start_times: pd.Series, boundaries: dict[str, str]) -> pd.Series:
    """Assign a temporal split using exclusive end boundaries."""
    train_start = pd.Timestamp(boundaries["train_start"])
    validation_start = pd.Timestamp(boundaries["validation_start"])
    test_start = pd.Timestamp(boundaries["test_start"])
    test_end = pd.Timestamp(boundaries["test_end"])

    if not train_start < validation_start < test_start < test_end:
        raise ValueError("Expected train < validation < test < test_end boundaries")

    timestamps = pd.to_datetime(start_times, errors="coerce")
    result = pd.Series("out_of_scope", index=timestamps.index, dtype="string")
    result.loc[(timestamps >= train_start) & (timestamps < validation_start)] = "train"
    result.loc[(timestamps >= validation_start) & (timestamps < test_start)] = "validation"
    result.loc[(timestamps >= test_start) & (timestamps < test_end)] = "test"
    return result

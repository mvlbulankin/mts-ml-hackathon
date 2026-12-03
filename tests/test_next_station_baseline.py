import numpy as np
import pandas as pd

from telecom_baseline.next_station_baseline import build_candidate_map, prediction_matrix


def test_transition_candidates_use_global_fallback_without_duplicates() -> None:
    transitions = pd.DataFrame(
        {
            "current_station_id": [1, 1, 1, 2],
            "next_station_id": [10, 11, 10, 99],
            "transition_count": [5, 3, 2, 1],
        }
    )
    candidate_map, global_candidates = build_candidate_map(transitions, top_k=3)

    assert global_candidates == [10, 11, 99]
    assert candidate_map[1] == [10, 11, 99]
    matrix = prediction_matrix(np.array([1, 42]), candidate_map, global_candidates, top_k=3)
    assert matrix.tolist() == [[10, 11, 99], [10, 11, 99]]

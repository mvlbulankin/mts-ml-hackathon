import json
from pathlib import Path

PRE_FINAL_BASELINE_CALLS = {
    "2fdecf11": "duration_baseline(pre_final_sessions)",
    "5a3cdbf2": "next_station_baseline(pre_final_sessions, top_k=5)",
    "080cb77c": "station_load_ml_experiment(",
    "fc436afd": "movement_baseline(pre_final_sessions)",
    "77ec0246": "inactivity_gap_contracts(pre_final_sessions, stations)",
}
PRE_FINAL_TEST_DISPLAY_CELLS = [
    "2fdecf11",
    "5a3cdbf2",
    "080cb77c",
    "f440b77a",
    "fc436afd",
    "77ec0246",
    "a07c0902",
    "a07c0905",
    "a07c0907",
    "a07c0910",
    "a15a0002",
    "a15a0003",
]


def _notebook_code() -> dict[str, str]:
    path = Path(__file__).parents[1] / "notebooks" / "solution.ipynb"
    notebook = json.loads(path.read_text())
    return {
        cell["id"]: "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    }


def test_pre_final_baseline_cells_exclude_november() -> None:
    code = _notebook_code()

    for cell_id, call in PRE_FINAL_BASELINE_CALLS.items():
        assert call in code[cell_id]
    for cell_id in PRE_FINAL_TEST_DISPLAY_CELLS:
        assert '"test"' not in code[cell_id]


def test_november_final_evaluation_is_called_exactly_once() -> None:
    code = _notebook_code()
    final_calls = {
        cell_id: source
        for cell_id, source in code.items()
        if "final_november_evaluation(" in source
    }

    assert list(final_calls) == ["a08c1102"]
    assert "final_november_evaluation(sessions, stations, seed=SEED)" in final_calls[
        "a08c1102"
    ]


def test_demo_report_reuse_requires_same_station() -> None:
    code = _notebook_code()

    assert (
        "if rank == 1 and scenario_start == demo_start and scenario_station == demo_station:"
        in code["a07c0907"]
    )

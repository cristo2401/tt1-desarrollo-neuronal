from __future__ import annotations

from neurodev_phase475.discovery import add_successors


def test_successors_do_not_cross_task_boundaries() -> None:
    base = {
        "life_key": "life",
        "context": [0.0] * 14,
        "valid_actions": ["NOOP"],
    }
    rows = [
        {**base, "decision_step": 30, "task": "a"},
        {**base, "decision_step": 90, "task": "a"},
        {**base, "decision_step": 150, "task": "b"},
    ]
    result = add_successors(rows)
    assert result[0]["done"] is False
    assert result[0]["next_context"] == [0.0] * 14
    assert result[1]["done"] is True
    assert result[2]["done"] is True

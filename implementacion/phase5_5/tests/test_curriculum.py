from __future__ import annotations

from neurodev_phase55.curriculum import make_curriculum


def test_curriculum_is_reproducible_and_long() -> None:
    first = make_curriculum("local", 81, 12)
    second = make_curriculum("local", 81, 12)
    assert first == second
    assert len(first) == 12


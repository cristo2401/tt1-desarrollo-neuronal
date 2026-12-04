from __future__ import annotations

import numpy as np
import pytest

from neurodev_phase4.benchmarks.morpho_arena import ArenaAction, IndividualMorphoArena


def test_morpho_arena_is_seed_deterministic_and_partially_observable() -> None:
    first = IndividualMorphoArena()
    second = IndividualMorphoArena()
    first_observation, first_state = first.reset(20260819)
    second_observation, second_state = second.reset(20260819)
    np.testing.assert_array_equal(first_observation, second_observation)
    assert first_state == second_state
    assert first_observation.shape == (8,)
    assert tuple(first_observation[:2]) != tuple(first_state.goal)
    for action in (ArenaAction.STAY, ArenaAction.STAY, ArenaAction.STAY):
        left = first.step(action)
        right = second.step(action)
        assert left.state == right.state
        np.testing.assert_array_equal(left.observation, right.observation)


def test_morpho_arena_excludes_later_phase_social_mechanisms() -> None:
    arena = IndividualMorphoArena()
    assert not arena.opponents_enabled
    assert not arena.communication_enabled
    assert not arena.teams_enabled
    assert not arena.self_play_enabled
    with pytest.raises(RuntimeError):
        arena.step(ArenaAction.STAY)

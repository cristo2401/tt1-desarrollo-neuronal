"""MorphoArena individual mínimo, determinista y sin infraestructura de RL."""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray


class ArenaAction(IntEnum):
    STAY = 0
    NORTH = 1
    EAST = 2
    SOUTH = 3
    WEST = 4


@dataclass(frozen=True, slots=True)
class MorphoArenaConfig:
    width: int = 9
    height: int = 9
    horizon: int = 40
    local_radius: int = 2
    step_cost: float = -0.01
    goal_reward: float = 1.0

    def __post_init__(self) -> None:
        if min(self.width, self.height) < 5:
            raise ValueError("arena dimensions must be at least five")
        if self.horizon <= 0 or self.local_radius <= 0:
            raise ValueError("horizon and radius must be positive")


@dataclass(frozen=True, slots=True)
class ArenaState:
    position: tuple[int, int]
    goal: tuple[int, int]
    step: int
    terminated: bool


@dataclass(frozen=True, slots=True)
class StepResult:
    observation: NDArray[np.float32]
    reward: float
    terminated: bool
    truncated: bool
    state: ArenaState


class IndividualMorphoArena:
    """Un agente, reglas fijas por episodio, sin equipos, comunicación u oponentes."""

    action_count = 5
    opponents_enabled = False
    communication_enabled = False
    teams_enabled = False
    self_play_enabled = False

    def __init__(self, config: MorphoArenaConfig | None = None) -> None:
        self.config = config or MorphoArenaConfig()
        self._state: ArenaState | None = None

    @property
    def state(self) -> ArenaState:
        if self._state is None:
            raise RuntimeError("reset must be called before reading state")
        return self._state

    def reset(self, seed: int) -> tuple[NDArray[np.float32], ArenaState]:
        rng = random.Random(seed)
        position = (rng.randrange(self.config.width), rng.randrange(self.config.height))
        choices = [
            (x, y)
            for x in range(self.config.width)
            for y in range(self.config.height)
            if (x, y) != position
        ]
        goal = choices[rng.randrange(len(choices))]
        self._state = ArenaState(position, goal, 0, False)
        return self._observe(self._state), self._state

    def step(self, action: int | ArenaAction) -> StepResult:
        state = self.state
        if state.terminated:
            raise RuntimeError("cannot step a completed episode")
        try:
            parsed = ArenaAction(action)
        except ValueError as error:
            raise ValueError(f"invalid individual action: {action}") from error
        dx, dy = {
            ArenaAction.STAY: (0, 0),
            ArenaAction.NORTH: (0, -1),
            ArenaAction.EAST: (1, 0),
            ArenaAction.SOUTH: (0, 1),
            ArenaAction.WEST: (-1, 0),
        }[parsed]
        x = min(self.config.width - 1, max(0, state.position[0] + dx))
        y = min(self.config.height - 1, max(0, state.position[1] + dy))
        next_step = state.step + 1
        reached = (x, y) == state.goal
        truncated = next_step >= self.config.horizon and not reached
        self._state = ArenaState((x, y), state.goal, next_step, reached or truncated)
        reward = self.config.goal_reward if reached else self.config.step_cost
        return StepResult(
            self._observe(self._state), reward, reached, truncated, self._state
        )

    def _observe(self, state: ArenaState) -> NDArray[np.float32]:
        radius = self.config.local_radius
        dx = state.goal[0] - state.position[0]
        dy = state.goal[1] - state.position[1]
        visible_dx = float(max(-radius, min(radius, dx))) / radius
        visible_dy = float(max(-radius, min(radius, dy))) / radius
        goal_visible = float(abs(dx) <= radius and abs(dy) <= radius)
        x, y = state.position
        return np.asarray(
            (
                visible_dx,
                visible_dy,
                goal_visible,
                float(y == 0),
                float(x == self.config.width - 1),
                float(y == self.config.height - 1),
                float(x == 0),
                state.step / self.config.horizon,
            ),
            dtype=np.float32,
        )

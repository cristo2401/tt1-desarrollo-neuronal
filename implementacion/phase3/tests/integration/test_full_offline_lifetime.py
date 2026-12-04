from __future__ import annotations

import math

from conftest import make_snapshot, registry_with_module

from neurodev_phase3.benchmarks.synthetic_capacity import synthetic_lifetime
from neurodev_phase3.controllers.development_heuristic import HeuristicDevelopmentController
from neurodev_phase3.homeostasis.manager import HomeostasisManager
from neurodev_phase3.memory.replay_buffer import ReplayBuffer
from neurodev_phase3.organism.lifetime import LifetimeOrchestrator, LifetimeState
from neurodev_phase3.regulation.adaptive_rules import AdaptiveRuleRegulator


def test_full_lifetime_no_nan() -> None:
    tasks = synthetic_lifetime(32, 50)
    state = LifetimeState(
        registry_with_module(),
        HomeostasisManager(),
        HeuristicDevelopmentController(),
        AdaptiveRuleRegulator(),
        ReplayBuffer(capacity=50, seed=50),
    )
    orchestrator = LifetimeOrchestrator(state)
    for index, task in enumerate(tasks, start=1):
        state.replay.add_batch(task.observations, task.targets, task_id=task.task.value)
        decision, controls = orchestrator.diagnostic_cycle(
            make_snapshot(
                step=index * 500,
                task_id=task.task.value,
                plateau=float(index in {2, 3}),
                novelty=float(index in {2, 4}),
                interference=float(index >= 3),
                saturation=0.5,
            ),
            current_width=128,
            estimated_parameters_after=150_000,
        )
        assert math.isfinite(controls.lr_multiplier)
        assert math.isfinite(controls.replay_ratio)
        assert decision.decision_id

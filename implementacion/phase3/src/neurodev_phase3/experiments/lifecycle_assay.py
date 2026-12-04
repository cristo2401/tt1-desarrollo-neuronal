"""Ensayo entrenado de control nulo: MATURE→DORMANT→DEAD y compactación exacta."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, cast

import torch
from neurodev_phase2.development.actions import StructuralAction
from neurodev_phase2.development.engine import StructuralEngine, StructuralSafetyKernel
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.compaction import parameter_count
from torch import nn

from neurodev_phase3.benchmarks.synthetic_capacity import SyntheticTask, generate_task
from neurodev_phase3.controllers.actions import DevelopmentAction, DevelopmentDecision
from neurodev_phase3.controllers.development_heuristic import HeuristicDevelopmentController
from neurodev_phase3.experiments.diagnostic_builder import build_diagnostic_snapshot
from neurodev_phase3.experiments.lifetime_runner import JsonlSink, _execute_decision
from neurodev_phase3.homeostasis.constraints import HomeostasisConstraints
from neurodev_phase3.homeostasis.manager import HomeostasisManager
from neurodev_phase3.homeostasis.safety_kernel import IndividualSafetyKernel
from neurodev_phase3.memory.replay_buffer import ReplayBuffer
from neurodev_phase3.organism.lifecycle import LifecycleRegistry
from neurodev_phase3.organism.lifetime import LifetimeOrchestrator, LifetimeState
from neurodev_phase3.regulation.adaptive_rules import AdaptiveRuleRegulator
from neurodev_phase3.resources.vram import VRAMContract


def execute_lifecycle_assay(output_dir: Path, device: torch.device) -> Path:
    """Entrena la base y prueba que un bloque nulo protegido de aprendizaje muera seguro."""
    torch.manual_seed(3701)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(3701)
        torch.cuda.reset_peak_memory_stats(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    events = JsonlSink(output_dir / "events.jsonl")
    train = generate_task(SyntheticTask.SIMPLE_LINEAR, 4096, 3701)
    validation = generate_task(SyntheticTask.SIMPLE_LINEAR, 512, 13701)
    train_x, train_y = train.observations.to(device), train.targets.to(device)
    val_x, val_y = validation.observations.to(device), validation.targets.to(device)
    model = DynamicMLP(2, 16, 2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    engine = StructuralEngine(
        OrganismState(model, optimizer, initial_snapshot(model, ("hidden",))),
        safety=StructuralSafetyKernel(hard_parameter_cap=700),
    )
    started = time.perf_counter()
    _train_steps(engine, train_x, train_y, 300, 3701)
    engine.state.optimizer.zero_grad(set_to_none=True)
    added = engine.mutate(
        MutationProposal("assay-null-block", StructuralAction.ADD_BLOCK, "hidden"),
        val_x[:128],
        val_y[:128],
    )
    if not added.committed:
        raise RuntimeError("null block assay could not create its controlled module")
    model = cast(DynamicMLP, engine.state.model)
    for parameter in model.blocks[0].parameters():
        parameter.requires_grad_(False)

    registry = LifecycleRegistry()
    registry.birth(
        module_id="base-hidden",
        module_type="ProtectedBaseCohort",
        parent_module_ids=(),
        birth_mutation_id="initial",
        birth_step=0,
        unit_ids=(),
        parameter_ids=(),
        protected=True,
        runtime_path="hidden",
        cohort_indices=tuple(range(16)),
    )
    constraints = HomeostasisConstraints(
        minimum_maturity_age=500,
        minimum_diagnostic_windows=3,
        structural_cooldown=500,
        persistence_windows=3,
        prune_threshold=0.65,
        dormant_observation_steps=500,
        hard_parameter_cap=700,
    )
    lifetime = LifetimeState(
        registry,
        HomeostasisManager(constraints),
        HeuristicDevelopmentController(),
        AdaptiveRuleRegulator(),
        ReplayBuffer(seed=3701),
        safety=IndividualSafetyKernel(hard_parameter_cap=700),
        global_step=300,
        task_id=SyntheticTask.SIMPLE_LINEAR.value,
    )
    orchestrator = LifetimeOrchestrator(lifetime)
    birth_decision = DevelopmentDecision(
        "assay-birth",
        300,
        SyntheticTask.SIMPLE_LINEAR.value,
        DevelopmentAction.ADD_BLOCK,
        DevelopmentAction.ADD_BLOCK,
        "base-hidden",
        1,
        (),
        ("CONTROLLED_NULL_XAI_ASSAY",),
    )
    orchestrator.record_birth(
        birth_decision,
        module_id="null-block",
        module_type="ResidualMLPBlock",
        birth_mutation_id="assay-null-block",
        unit_ids=(),
        parameter_ids=tuple(
            name for name, _ in model.named_parameters() if name.startswith("blocks.0")
        ),
        runtime_path="blocks.0",
    )
    action_log: list[dict[str, Any]] = []
    loss_history: list[float] = []
    contract = VRAMContract()
    while engine.state.global_step < 1600 and len(cast(DynamicMLP, engine.state.model).blocks) == 1:
        _train_steps(engine, train_x, train_y, 50, 3701 + engine.state.global_step)
        model = cast(DynamicMLP, engine.state.model)
        with torch.inference_mode():
            val_loss = float(nn.functional.cross_entropy(model(val_x), val_y).item())
        snapshot = build_diagnostic_snapshot(
            model,
            registry,
            val_x[:256],
            val_y[:256],
            global_step=engine.state.global_step,
            task_id=SyntheticTask.SIMPLE_LINEAR.value,
            train_loss=val_loss,
            validation_loss=val_loss,
            loss_history=tuple(loss_history),
            novelty=0.0,
            interference=0.0,
            forgetting=0.0,
            hard_parameter_cap=700,
            recent_actions=tuple(item["action"] for item in action_log),
            gradient_ratios={},
        )
        loss_history.append(val_loss)
        decision, _ = orchestrator.diagnostic_cycle(
            snapshot,
            current_width=model.hidden_width,
            estimated_parameters_after=parameter_count(model),
            allow_structural_action=True,
        )
        if decision.selected_action is DevelopmentAction.NOOP:
            continue
        before_logits = model(val_x[:128]).detach().clone()
        outcome = _execute_decision(
            engine,
            orchestrator,
            decision,
            val_x[:128],
            val_y[:128],
            contract,
            events,
        )
        after_logits = engine.state.model(val_x[:128]).detach().clone()
        action_log.append(
            {
                "step": engine.state.global_step,
                "action": decision.selected_action.value,
                "outcome": outcome,
                "max_logit_delta": float((after_logits - before_logits).abs().max().item()),
            }
        )

    active_parameters = {id(parameter) for parameter in engine.state.model.parameters()}
    optimizer_parameters = {
        id(parameter)
        for group in engine.state.optimizer.param_groups
        for parameter in group["params"]
    }
    summary = {
        "status": ("PASSED" if len(cast(DynamicMLP, engine.state.model).blocks) == 0 else "FAILED"),
        "trained_steps": engine.state.global_step,
        "actions": action_log,
        "lifecycle": registry.modules["null-block"].lifecycle_state,
        "params_with_null_block": added.params_after,
        "params_after_compaction": parameter_count(engine.state.model),
        "optimizer_exact_coverage": active_parameters == optimizer_parameters,
        "wall_seconds": time.perf_counter() - started,
        "vram": contract.snapshot(device).to_dict(),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if summary["status"] != "PASSED":
        raise RuntimeError("lifecycle null-module assay did not reach DEAD")
    return output_dir


def _train_steps(
    engine: StructuralEngine, x: torch.Tensor, y: torch.Tensor, steps: int, seed: int
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        indices = torch.randint(0, len(y), (128,), generator=generator).to(y.device)
        optimizer = engine.state.optimizer
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(engine.state.model(x[indices]), y[indices])
        loss.backward()  # type: ignore[no-untyped-call]
        optimizer.step()
        engine.state.global_step += 1

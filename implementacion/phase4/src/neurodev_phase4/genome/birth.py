"""Nacimiento darwiniano: solo g y linaje cruzan la frontera generacional."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import torch
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase3.controllers.development_heuristic import (
    HeuristicDevelopmentController,
)
from neurodev_phase3.homeostasis.manager import HomeostasisManager
from neurodev_phase3.memory.replay_buffer import ReplayBuffer
from neurodev_phase3.organism.lifecycle import LifecycleRegistry, ModuleLifecycleState
from neurodev_phase3.organism.lifetime import LifetimeState
from neurodev_phase3.regulation.adaptive_rules import AdaptiveRuleRegulator
from torch import nn

from neurodev_phase4.genome.decoder import DecodedGenome, decode_genome
from neurodev_phase4.genome.representation import TypedGenome


@dataclass(frozen=True, slots=True)
class BirthSpec:
    birth_id: str
    birth_seed: int
    replay_seed: int
    input_features: int = 784
    hidden_width: int = 128
    classes: int = 10


@dataclass(slots=True)
class OrganismInstance:
    organism_id: str
    genome: TypedGenome
    decoded: DecodedGenome
    birth: BirthSpec
    model: DynamicMLP
    optimizer: torch.optim.AdamW
    lifetime: LifetimeState
    initial_model_hash: str

    def assert_newborn(self) -> None:
        if self.model.blocks:
            raise RuntimeError("newborn inherited adult architecture")
        if self.optimizer.state:
            raise RuntimeError("newborn inherited optimizer state")
        if self.lifetime.replay.items:
            raise RuntimeError("newborn inherited replay")
        if self.lifetime.global_step != 0 or self.lifetime.decision_history:
            raise RuntimeError("newborn inherited vital history")


def birth_organism(genome: TypedGenome, spec: BirthSpec) -> OrganismInstance:
    decoded = decode_genome(genome)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.birth_seed)
        model = DynamicMLP(spec.input_features, spec.hidden_width, spec.classes)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    lifecycle = _seed_lifecycle(model)
    homeostasis = HomeostasisManager(
        decoded.development.homeostasis,
        decoded.development.growth_weights,
        decoded.development.prune_weights,
    )
    lifetime = LifetimeState(
        lifecycle=lifecycle,
        homeostasis=homeostasis,
        controller=HeuristicDevelopmentController(decoded.development.controller),
        regulator=AdaptiveRuleRegulator(decoded.learning.regulator),
        replay=ReplayBuffer(capacity=500, seed=spec.replay_seed),
    )
    instance = OrganismInstance(
        organism_id=f"organism-{spec.birth_id}",
        genome=genome,
        decoded=decoded,
        birth=spec,
        model=model,
        optimizer=optimizer,
        lifetime=lifetime,
        initial_model_hash=model_state_hash(model),
    )
    instance.assert_newborn()
    return instance


def model_state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _seed_lifecycle(model: DynamicMLP) -> LifecycleRegistry:
    registry = LifecycleRegistry()
    registry.birth(
        module_id="protected-seed",
        module_type="DynamicMLPSeed",
        parent_module_ids=(),
        birth_mutation_id="DARWINIAN_BIRTH",
        birth_step=-500,
        unit_ids=tuple(f"seed-unit-{index:04d}" for index in range(model.hidden_width)),
        parameter_ids=tuple(name for name, _ in model.named_parameters()),
        protected=True,
        runtime_path="hidden",
        reason_codes=("PROTECTED_SEED_ARCHITECTURE",),
    )
    registry.modules["protected-seed"].diagnostic_windows = 3
    registry.transition(
        "protected-seed",
        ModuleLifecycleState.MATURE,
        0,
        ("SEED_ARCHITECTURE_READY",),
    )
    return registry


def newborn_summary(instance: OrganismInstance) -> dict[str, Any]:
    return {
        "organism_id": instance.organism_id,
        "genome_id": instance.genome.genome_id,
        "genome_hash": instance.genome.genome_hash,
        "birth_seed": instance.birth.birth_seed,
        "model_hash": instance.initial_model_hash,
        "optimizer_state_entries": len(instance.optimizer.state),
        "replay_items": len(instance.lifetime.replay.items),
        "blocks": len(instance.model.blocks),
        "global_step": instance.lifetime.global_step,
    }

"""Vía lineal segura más residual modal heredable y protegido."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import torch
from neurodev_phase58.genome import GenomeKind, GenomeSpec, HeritableGenome
from neurodev_phase587.models import Condition as P587Condition
from neurodev_phase587.models import StableCompartmentalOrganism
from neurodev_phase588.models import (
    GenericLinearSensor,
    RLSensor,
    TemporalSensor,
    VisionSensor,
)
from torch import Tensor, nn


class Condition(StrEnum):
    GATED_MODAL_STAGED = "GATED_MODAL_STAGED"
    GATED_MODAL_UNSTAGED = "GATED_MODAL_UNSTAGED"
    GENERIC_SENSORY_STABLE = "GENERIC_SENSORY_STABLE"
    GATED_MODAL_RESET_CORE = "GATED_MODAL_RESET_CORE"
    GATED_MODAL_FROZEN_RESIDUAL = "GATED_MODAL_FROZEN_RESIDUAL"
    CAPACITY_MATCHED_PHENOTYPE = "CAPACITY_MATCHED_PHENOTYPE"


@dataclass(frozen=True, slots=True)
class FamilySpec:
    name: str
    input_features: int
    outputs: int
    domain: str


DOMAIN_BY_FAMILY = {
    "text20": "language",
    "har": "temporal",
    "k49lt": "vision",
    "cifar100": "vision",
    "cartpole": "rl",
    "acrobot": "rl",
}


class SafeGatedSensoryGenome(nn.Module):
    def __init__(self, families: list[FamilySpec], *, modal: bool) -> None:
        super().__init__()
        self.substrate = HeritableGenome(
            GenomeSpec(
                GenomeKind.ATTENTION_RESIDUAL,
                input_dimension=16,
                model_dimension=48,
                classes=2,
                rank=8,
                slots=8,
                attention_heads=4,
                output_scale=0.6,
            )
        )
        self.linear = nn.ModuleDict(
            {family.name: GenericLinearSensor(family.input_features) for family in families}
        )
        self.modal = nn.ModuleDict()
        self.gates = nn.ParameterDict()
        if modal:
            temporal = TemporalSensor()
            vision = VisionSensor()
            rl = RLSensor()
            nn.init.zeros_(temporal.projection.weight)
            nn.init.zeros_(temporal.projection.bias)
            nn.init.zeros_(vision.projection.weight)
            nn.init.zeros_(vision.projection.bias)
            final_rl = cast(nn.Linear, rl.network[-1])
            nn.init.zeros_(final_rl.weight)
            nn.init.zeros_(final_rl.bias)
            self.modal.update({"temporal": temporal, "vision": vision, "rl": rl})
            for family in ("har", "k49lt", "cifar100", "cartpole", "acrobot"):
                self.gates[family] = nn.Parameter(torch.tensor(-2.5))
        self.fusion_gate = nn.Parameter(torch.tensor(-0.5))

    def sensory_tokens(self, family: str, values: Tensor) -> Tensor:
        tokens = self.linear[family](family, values)
        domain = DOMAIN_BY_FAMILY[family]
        if domain in self.modal:
            residual = self.modal[domain](family, values)
            tokens = tokens + torch.sigmoid(self.gates[family]) * residual
        return cast(Tensor, tokens)

    def forward(self, family: str, values: Tensor) -> Tensor:
        encoder = self.substrate.encoder
        if encoder is None:
            raise RuntimeError("safe sensory genome has no encoder")
        encoded, _, _ = encoder(self.sensory_tokens(family, values))
        return cast(Tensor, encoded)

    def freeze_substrate(self) -> None:
        encoder = self.substrate.encoder
        if encoder is not None:
            for parameter in encoder.parameters():
                parameter.requires_grad_(False)
        head = self.substrate.head
        if head is not None:
            for parameter in head.parameters():
                parameter.requires_grad_(False)

    def freeze_modal(self, domain: str | None = None) -> None:
        modules = self.modal.values() if domain is None else (self.modal[domain],)
        for module in modules:
            for parameter in module.parameters():
                parameter.requires_grad_(False)


class CalibratedOrganism(StableCompartmentalOrganism):
    def __init__(self, families: list[FamilySpec], condition: Condition) -> None:
        super().__init__(cast(Any, families), P587Condition.CANONICAL_COMPARTMENTAL)
        self.condition = cast(Any, condition)
        self.calibration_condition = condition
        self.canonicalizers = nn.ModuleDict()
        self.branches = nn.ModuleList()
        self.branch_active = []
        self.branch_domains = []
        if condition is Condition.CAPACITY_MATCHED_PHENOTYPE:
            self.genome = None
            self.add_branch(3300, domain="*")
        else:
            self.genome = SafeGatedSensoryGenome(
                families,
                modal=condition is not Condition.GENERIC_SENSORY_STABLE,
            )  # type: ignore[assignment]

    def encode(self, family: str, inputs: Tensor) -> tuple[Tensor, Tensor | None, Tensor]:
        domain = DOMAIN_BY_FAMILY[family]
        self._last_domain = domain
        phenotype_tokens = self.adapters[family](inputs).reshape(
            inputs.shape[0], self.token_count, self.token_dimension
        )
        body_tokens = torch.nn.functional.gelu(self.body_projection(phenotype_tokens))
        body_tokens = cast(Tensor, self.body_norm(body_tokens))
        body_latent = torch.cat(
            (body_tokens.mean(dim=1), body_tokens.amax(dim=1), body_tokens[:, -1]), dim=-1
        )
        hidden = body_latent
        gene_latent: Tensor | None = None
        if self.genome is not None:
            sensory = cast(SafeGatedSensoryGenome, self.genome)
            genetic_tokens = sensory(family, inputs)
            gene_latent = torch.cat(
                (
                    genetic_tokens.mean(dim=1),
                    genetic_tokens.amax(dim=1),
                    genetic_tokens[:, -1],
                ),
                dim=-1,
            )
            hidden = hidden + torch.sigmoid(sensory.fusion_gate) * gene_latent
        for active, branch_domain, raw_branch in zip(
            self.branch_active, self.branch_domains, self.branches, strict=True
        ):
            if active and branch_domain in (domain, "*"):
                hidden = hidden + raw_branch(hidden)
        return hidden, gene_latent, body_latent

    def stage_after(self, family: str) -> None:
        if self.calibration_condition is not Condition.GATED_MODAL_STAGED or self.genome is None:
            return
        sensory = cast(SafeGatedSensoryGenome, self.genome)
        if family == "k49lt":
            sensory.freeze_modal("vision")
        elif family == "cartpole":
            sensory.freeze_modal("rl")

    def architecture(self) -> dict[str, Any]:
        payload = super().architecture()
        payload["sensory_genome"] = self.genome is not None
        payload["staged_modal_freeze"] = self.calibration_condition is Condition.GATED_MODAL_STAGED
        payload["output_heads_in_genome"] = False
        return payload


def initialize_organism(
    families: list[FamilySpec],
    condition: Condition,
    source_checkpoint: Path,
    seed: int,
    device: torch.device,
) -> CalibratedOrganism:
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        organism = CalibratedOrganism(families, condition).to(device)
    if organism.genome is None:
        return organism
    genome = cast(SafeGatedSensoryGenome, organism.genome)
    if condition is not Condition.GATED_MODAL_RESET_CORE:
        payload = cast(
            dict[str, Any],
            torch.load(source_checkpoint, map_location="cpu", weights_only=True),
        )
        source = cast(dict[str, Tensor], payload["genome_state_dict"])
        target = genome.substrate.state_dict()
        for name, value in source.items():
            if name.startswith("encoder.") and name in target and target[name].shape == value.shape:
                target[name] = value.detach().clone()
        genome.substrate.load_state_dict(target)
    genome.freeze_substrate()
    if condition is Condition.GATED_MODAL_FROZEN_RESIDUAL:
        genome.freeze_modal()
    return organism

"""Genotipo con órganos de texto, tiempo, visión y RL."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import torch
from neurodev_phase58.genome import GenomeKind, GenomeSpec, HeritableGenome
from neurodev_phase587.models import Condition as P587Condition
from neurodev_phase587.models import GeneticCompartment, StableCompartmentalOrganism
from torch import Tensor, nn


class Condition(StrEnum):
    MODULAR_SENSORY_STABLE = "MODULAR_SENSORY_STABLE"
    MODULAR_SENSORY_COMPARTMENTAL = "MODULAR_SENSORY_COMPARTMENTAL"
    MODULAR_SENSORY_RESET_CORE = "MODULAR_SENSORY_RESET_CORE"
    GENERIC_LINEAR_STABLE = "GENERIC_LINEAR_STABLE"
    MODULAR_SENSORY_FROZEN = "MODULAR_SENSORY_FROZEN"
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


class TextSensor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(4096, 128)

    def forward(self, family: str, values: Tensor) -> Tensor:
        del family
        return cast(Tensor, self.projection(values).reshape(values.shape[0], 8, 16))


class TemporalSensor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(9, 32, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.projection = nn.Linear(32, 16)

    def forward(self, family: str, values: Tensor) -> Tensor:
        del family
        sequence = values.reshape(values.shape[0], 128, 9).transpose(1, 2)
        encoded = self.network(sequence).transpose(1, 2)
        return cast(Tensor, self.projection(encoded))


class VisionSensor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 4)),
        )
        self.projection = nn.Linear(32, 16)

    def forward(self, family: str, values: Tensor) -> Tensor:
        if family == "k49lt":
            image = values.reshape(values.shape[0], 1, 28, 28)
        elif family == "cifar100":
            image = values.reshape(values.shape[0], 3, 32, 32).mean(dim=1, keepdim=True)
        else:
            raise ValueError(f"unsupported vision family {family}")
        encoded = self.network(image).flatten(2).transpose(1, 2)
        return cast(Tensor, self.projection(encoded))


class RLSensor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Linear(64, 128))

    def forward(self, family: str, values: Tensor) -> Tensor:
        del family
        if values.shape[1] < 6:
            values = torch.nn.functional.pad(values, (0, 6 - values.shape[1]))
        return cast(Tensor, self.network(values).reshape(values.shape[0], 8, 16))


class GenericLinearSensor(nn.Module):
    def __init__(self, input_features: int) -> None:
        super().__init__()
        self.projection = nn.Linear(input_features, 128)

    def forward(self, family: str, values: Tensor) -> Tensor:
        del family
        return cast(Tensor, self.projection(values).reshape(values.shape[0], 8, 16))


class SensoryGenome(nn.Module):
    def __init__(self, families: list[FamilySpec], *, generic: bool, compartments: bool) -> None:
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
        if generic:
            self.sensors = nn.ModuleDict(
                {family.name: GenericLinearSensor(family.input_features) for family in families}
            )
        else:
            self.sensors = nn.ModuleDict(
                {
                    "language": TextSensor(),
                    "temporal": TemporalSensor(),
                    "vision": VisionSensor(),
                    "rl": RLSensor(),
                }
            )
        self.generic = generic
        self.compartments = nn.ModuleDict(
            {domain: GeneticCompartment(48) for domain in ("language", "temporal", "vision", "rl")}
            if compartments
            else {}
        )
        self.fusion_gate = nn.Parameter(torch.tensor(-0.5))

    def sensory_tokens(self, family: str, values: Tensor) -> Tensor:
        key = family if self.generic else DOMAIN_BY_FAMILY[family]
        sensor = self.sensors[key]
        return cast(Tensor, sensor(family, values))

    def forward(self, family: str, values: Tensor) -> Tensor:
        tokens = self.sensory_tokens(family, values)
        encoder = self.substrate.encoder
        if encoder is None:
            raise RuntimeError("sensory genome has no central encoder")
        encoded, _, _ = encoder(tokens)
        domain = DOMAIN_BY_FAMILY[family]
        if domain in self.compartments:
            encoded = self.compartments[domain](encoded)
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

    def freeze_sensors(self) -> None:
        for parameter in self.sensors.parameters():
            parameter.requires_grad_(False)


class ModalSensoryOrganism(StableCompartmentalOrganism):
    def __init__(self, families: list[FamilySpec], condition: Condition) -> None:
        super().__init__(cast(Any, families), P587Condition.CANONICAL_COMPARTMENTAL)
        self.condition = cast(Any, condition)
        self.canonicalizers = nn.ModuleDict()
        self.branches = nn.ModuleList()
        self.branch_active = []
        self.branch_domains = []
        if condition is Condition.CAPACITY_MATCHED_PHENOTYPE:
            self.genome = None
            self.add_branch(1900, domain="*")
        else:
            self.genome = SensoryGenome(
                families,
                generic=condition is Condition.GENERIC_LINEAR_STABLE,
                compartments=condition is Condition.MODULAR_SENSORY_COMPARTMENTAL,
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
            sensory_genome = cast(SensoryGenome, self.genome)
            genetic_tokens = sensory_genome(family, inputs)
            gene_latent = torch.cat(
                (
                    genetic_tokens.mean(dim=1),
                    genetic_tokens.amax(dim=1),
                    genetic_tokens[:, -1],
                ),
                dim=-1,
            )
            hidden = hidden + torch.sigmoid(sensory_genome.fusion_gate) * gene_latent
        for active, branch_domain, raw_branch in zip(
            self.branch_active, self.branch_domains, self.branches, strict=True
        ):
            if active and branch_domain in (domain, "*"):
                hidden = hidden + raw_branch(hidden)
        return hidden, gene_latent, body_latent

    def architecture(self) -> dict[str, Any]:
        payload = super().architecture()
        payload["sensory_genome"] = self.genome is not None
        payload["output_heads_in_genome"] = False
        return payload


def initialize_organism(
    families: list[FamilySpec],
    condition: Condition,
    source_checkpoint: Path,
    seed: int,
    device: torch.device,
) -> ModalSensoryOrganism:
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        organism = ModalSensoryOrganism(families, condition).to(device)
    if organism.genome is None:
        return organism
    genome = cast(SensoryGenome, organism.genome)
    if condition is not Condition.MODULAR_SENSORY_RESET_CORE:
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
    if condition is Condition.MODULAR_SENSORY_FROZEN:
        genome.freeze_sensors()
    return organism

"""Separación de interfaz fenotípica y genética con plasticidad por dominio."""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import torch
from neurodev_phase58.genome import GenomeKind, GenomeSpec, HeritableGenome
from torch import Tensor, nn


class Condition(StrEnum):
    CANONICAL_COMPARTMENTAL = "CANONICAL_COMPARTMENTAL"
    CANONICAL_STABLE_ONLY = "CANONICAL_STABLE_ONLY"
    CANONICAL_RESET_COMPARTMENTAL = "CANONICAL_RESET_COMPARTMENTAL"
    CANONICAL_PLASTIC_CORE = "CANONICAL_PLASTIC_CORE"
    LEARNED_INTERFACE_COMPARTMENTAL = "LEARNED_INTERFACE_COMPARTMENTAL"
    CANONICAL_CAPACITY_MATCHED = "CANONICAL_CAPACITY_MATCHED"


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


class FixedCanonicalizer(nn.Module):
    def __init__(self, input_features: int, output_features: int, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        projection = torch.randn(input_features, output_features, generator=generator)
        projection = projection / math.sqrt(input_features)
        self.projection: Tensor
        self.register_buffer("projection", projection)

    def forward(self, values: Tensor) -> Tensor:
        return values @ self.projection


class GeneticCompartment(nn.Module):
    def __init__(self, dimension: int, rank: int = 8) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.down = nn.Linear(dimension, rank, bias=False)
        self.up = nn.Linear(rank, dimension, bias=False)
        self.gate = nn.Parameter(torch.tensor(-1.0))
        nn.init.zeros_(self.up.weight)

    def forward(self, values: Tensor) -> Tensor:
        residual = self.up(torch.nn.functional.gelu(self.down(self.norm(values))))
        return cast(Tensor, values + torch.sigmoid(self.gate) * residual)


class CompartmentalGenome(nn.Module):
    def __init__(self, *, compartments: bool) -> None:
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
        self.compartments = nn.ModuleDict(
            {domain: GeneticCompartment(48) for domain in DOMAIN_BY_FAMILY.values()}
            if compartments
            else {}
        )
        self.fusion_gate = nn.Parameter(torch.tensor(-0.5))

    def forward(self, tokens: Tensor, domain: str) -> Tensor:
        encoder = self.substrate.encoder
        if encoder is None:
            raise RuntimeError("genetic substrate has no encoder")
        encoded, _, _ = encoder(tokens)
        if domain in self.compartments:
            encoded = self.compartments[domain](encoded)
        return cast(Tensor, encoded)

    def freeze_substrate(self) -> None:
        encoder = self.substrate.encoder
        if encoder is None:
            return
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        head = self.substrate.head
        if head is not None:
            for parameter in head.parameters():
                parameter.requires_grad_(False)


class DomainResidualBranch(nn.Module):
    def __init__(self, dimension: int, width: int) -> None:
        super().__init__()
        self.down = nn.Linear(dimension, width)
        self.up = nn.Linear(width, dimension)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, values: Tensor) -> Tensor:
        return cast(Tensor, self.up(torch.nn.functional.gelu(self.down(values))))


def _pool(values: Tensor) -> Tensor:
    return torch.cat((values.mean(dim=1), values.amax(dim=1), values[:, -1]), dim=-1)


class StableCompartmentalOrganism(nn.Module):
    token_count = 8
    token_dimension = 16
    model_dimension = 48
    latent_dimension = 144

    def __init__(self, families: list[FamilySpec], condition: Condition) -> None:
        super().__init__()
        self.condition = condition
        self.family_specs = {family.name: family for family in families}
        self.adapters = nn.ModuleDict(
            {
                family.name: nn.Linear(
                    family.input_features, self.token_count * self.token_dimension
                )
                for family in families
            }
        )
        self.canonicalizers = nn.ModuleDict(
            {
                family.name: FixedCanonicalizer(
                    family.input_features,
                    self.token_count * self.token_dimension,
                    587_000 + index * 101,
                )
                for index, family in enumerate(families)
            }
        )
        self.heads = nn.ModuleDict(
            {family.name: nn.Linear(self.latent_dimension, family.outputs) for family in families}
        )
        self.body_projection = nn.Linear(self.token_dimension, self.model_dimension)
        self.body_norm = nn.LayerNorm(self.model_dimension)
        self.branches = nn.ModuleList()
        self.branch_active: list[bool] = []
        self.branch_domains: list[str] = []
        self._last_domain = "language"
        if condition is Condition.CANONICAL_CAPACITY_MATCHED:
            self.genome: CompartmentalGenome | None = None
            self.add_branch(72, domain="*")
        else:
            has_compartments = condition is not Condition.CANONICAL_STABLE_ONLY
            self.genome = CompartmentalGenome(compartments=has_compartments)

    def encode(self, family: str, inputs: Tensor) -> tuple[Tensor, Tensor | None, Tensor]:
        domain = DOMAIN_BY_FAMILY[family]
        self._last_domain = domain
        phenotype_tokens = self.adapters[family](inputs).reshape(
            inputs.shape[0], self.token_count, self.token_dimension
        )
        body_tokens = torch.nn.functional.gelu(self.body_projection(phenotype_tokens))
        body_tokens = cast(Tensor, self.body_norm(body_tokens))
        body_latent = _pool(body_tokens)
        hidden = body_latent
        gene_latent: Tensor | None = None
        if self.genome is not None:
            if self.condition is Condition.LEARNED_INTERFACE_COMPARTMENTAL:
                gene_tokens = phenotype_tokens
            else:
                gene_tokens = self.canonicalizers[family](inputs).reshape(
                    inputs.shape[0], self.token_count, self.token_dimension
                )
            genetic_tokens = self.genome(gene_tokens, domain)
            gene_latent = _pool(genetic_tokens)
            hidden = hidden + torch.sigmoid(self.genome.fusion_gate) * gene_latent
        for active, branch_domain, raw_branch in zip(
            self.branch_active, self.branch_domains, self.branches, strict=True
        ):
            if active and branch_domain in (domain, "*"):
                branch = cast(DomainResidualBranch, raw_branch)
                hidden = hidden + branch(hidden)
        return hidden, gene_latent, body_latent

    def forward(self, family: str, inputs: Tensor) -> tuple[Tensor, Tensor | None]:
        hidden, gene_latent, _ = self.encode(family, inputs)
        logits = self.heads[family](hidden)
        gene_logits = self.heads[family](gene_latent) if gene_latent is not None else None
        return cast(Tensor, logits), cast(Tensor | None, gene_logits)

    def add_branch(self, width: int = 72, *, domain: str | None = None) -> DomainResidualBranch:
        selected_domain = self._last_domain if domain is None else domain
        branch = DomainResidualBranch(self.latent_dimension, width)
        self.branches.append(branch)
        self.branch_active.append(True)
        self.branch_domains.append(selected_domain)
        return branch

    def prune_redundant(self, threshold: float) -> list[int]:
        pruned: list[int] = []
        for index, raw_branch in enumerate(self.branches):
            if not self.branch_active[index]:
                continue
            branch = cast(DomainResidualBranch, raw_branch)
            rms = float(branch.up.weight.detach().float().square().mean().sqrt().cpu())
            if rms < threshold:
                self.branch_active[index] = False
                pruned.append(index)
        return pruned

    @property
    def active_branches(self) -> int:
        return sum(1 for active in self.branch_active if active)

    @property
    def active_parameters(self) -> int:
        inactive = sum(
            parameter.numel()
            for active, branch in zip(self.branch_active, self.branches, strict=True)
            if not active
            for parameter in branch.parameters()
        )
        return sum(parameter.numel() for parameter in self.parameters()) - inactive

    @property
    def genome_parameters(self) -> int:
        if self.genome is None:
            return 0
        return sum(parameter.numel() for parameter in self.genome.parameters())

    def state_hash(self) -> str:
        digest = hashlib.sha256()
        for name, value in sorted(self.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def architecture(self) -> dict[str, Any]:
        return {
            "condition": self.condition.value,
            "families": [asdict(item) for item in self.family_specs.values()],
            "branch_active": self.branch_active,
            "branch_domains": self.branch_domains,
            "active_parameters": self.active_parameters,
            "genome_parameters": self.genome_parameters,
            "fixed_interface_parameters": sum(
                buffer.numel()
                for module in self.canonicalizers.values()
                for buffer in module.buffers()
            ),
        }


def initialize_organism(
    families: list[FamilySpec],
    condition: Condition,
    source_checkpoint: Path,
    seed: int,
    device: torch.device,
) -> StableCompartmentalOrganism:
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        organism = StableCompartmentalOrganism(families, condition).to(device)
    if organism.genome is None:
        return organism
    if condition is not Condition.CANONICAL_RESET_COMPARTMENTAL:
        payload = cast(
            dict[str, Any],
            torch.load(source_checkpoint, map_location="cpu", weights_only=True),
        )
        source = cast(dict[str, Tensor], payload["genome_state_dict"])
        target = organism.genome.substrate.state_dict()
        for name, value in source.items():
            if name.startswith("encoder.") and name in target and target[name].shape == value.shape:
                target[name] = value.detach().clone()
        organism.genome.substrate.load_state_dict(target)
    if condition is not Condition.CANONICAL_PLASTIC_CORE:
        organism.genome.freeze_substrate()
    return organism

"""Genoma latente heredable y fenotipo heterogéneo con crecimiento residual."""

from __future__ import annotations

import copy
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
    FULL_INHERITED_DUAL = "FULL_INHERITED_DUAL"
    ATTENTION_ONLY_DUAL = "ATTENTION_ONLY_DUAL"
    GENOME_RESET_DUAL = "GENOME_RESET_DUAL"
    FROZEN_INHERITED = "FROZEN_INHERITED"
    NO_GENOME = "NO_GENOME"
    CAPACITY_MATCHED_BODY = "CAPACITY_MATCHED_BODY"


@dataclass(frozen=True, slots=True)
class FamilySpec:
    name: str
    input_features: int
    outputs: int
    domain: str


class ResidualBranch(nn.Module):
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


class CrossFamilyOrganism(nn.Module):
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
        self.heads = nn.ModuleDict(
            {family.name: nn.Linear(self.latent_dimension, family.outputs) for family in families}
        )
        self.body_projection = nn.Linear(self.token_dimension, self.model_dimension)
        self.body_norm = nn.LayerNorm(self.model_dimension)
        self.branches = nn.ModuleList()
        self.branch_active: list[bool] = []
        self.genome: HeritableGenome | None
        if condition in (Condition.NO_GENOME, Condition.CAPACITY_MATCHED_BODY):
            self.genome = None
        else:
            self.genome = HeritableGenome(
                GenomeSpec(
                    GenomeKind.ATTENTION_RESIDUAL,
                    input_dimension=self.token_dimension,
                    model_dimension=self.model_dimension,
                    classes=2,
                    rank=8,
                    slots=8,
                    attention_heads=4,
                    output_scale=0.6,
                )
            )
        self.genetic_gate = nn.Parameter(torch.tensor(-0.5))
        if condition is Condition.CAPACITY_MATCHED_BODY:
            self.add_branch(72)

    def encode(self, family: str, inputs: Tensor) -> tuple[Tensor, Tensor | None, Tensor]:
        tokens = self.adapters[family](inputs).reshape(
            inputs.shape[0], self.token_count, self.token_dimension
        )
        body_tokens = torch.nn.functional.gelu(self.body_projection(tokens))
        body_tokens = cast(Tensor, self.body_norm(body_tokens))
        body_latent = _pool(body_tokens)
        gene_latent: Tensor | None = None
        hidden = body_latent
        if self.genome is not None:
            if self.genome.encoder is None:
                raise RuntimeError("configured genome has no encoder")
            encoded, _, _ = self.genome.encoder(tokens)
            gene_latent = _pool(encoded)
            hidden = hidden + torch.sigmoid(self.genetic_gate) * gene_latent
        for active, branch in zip(self.branch_active, self.branches, strict=True):
            if active:
                hidden = hidden + branch(hidden)
        return hidden, gene_latent, body_latent

    def forward(self, family: str, inputs: Tensor) -> tuple[Tensor, Tensor | None]:
        hidden, gene_latent, _ = self.encode(family, inputs)
        logits = self.heads[family](hidden)
        gene_logits = self.heads[family](gene_latent) if gene_latent is not None else None
        return cast(Tensor, logits), cast(Tensor | None, gene_logits)

    def add_branch(self, width: int = 72) -> ResidualBranch:
        branch = ResidualBranch(self.latent_dimension, width)
        self.branches.append(branch)
        self.branch_active.append(True)
        return branch

    def prune_redundant(self, threshold: float) -> list[int]:
        pruned: list[int] = []
        for index, raw_branch in enumerate(self.branches):
            if not self.branch_active[index]:
                continue
            branch = cast(ResidualBranch, raw_branch)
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
        encoder = self.genome.encoder
        if encoder is None:
            return 0
        return sum(parameter.numel() for parameter in encoder.parameters())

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
            "active_parameters": self.active_parameters,
            "genome_parameters": self.genome_parameters,
        }


def initialize_organism(
    families: list[FamilySpec],
    condition: Condition,
    source_checkpoint: Path,
    seed: int,
    device: torch.device,
) -> CrossFamilyOrganism:
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        organism = CrossFamilyOrganism(families, condition).to(device)
    if organism.genome is not None and condition is not Condition.GENOME_RESET_DUAL:
        payload = cast(
            dict[str, Any],
            torch.load(source_checkpoint, map_location="cpu", weights_only=True),
        )
        source = cast(dict[str, Tensor], payload["genome_state_dict"])
        target = organism.genome.state_dict()
        for name, value in source.items():
            if not name.startswith("encoder.") or name not in target:
                continue
            if condition is Condition.ATTENTION_ONLY_DUAL and (
                "adapter" in name or "residual" in name
            ):
                continue
            if target[name].shape == value.shape:
                target[name] = value.detach().clone()
        organism.genome.load_state_dict(target)
    if condition is Condition.FROZEN_INHERITED and organism.genome is not None:
        for parameter in organism.genome.parameters():
            parameter.requires_grad_(False)
    return organism


def reset_genome_copy(
    source: CrossFamilyOrganism, seed: int, device: torch.device
) -> CrossFamilyOrganism:
    clone = copy.deepcopy(source).to(device)
    if clone.genome is None:
        return clone
    devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        reset = HeritableGenome(clone.genome.spec).to(device)
    clone.genome.load_state_dict(reset.state_dict())
    return clone


def normalized_rl_score(family: str, mean_return: float) -> float:
    if family == "cartpole":
        return min(1.0, max(0.0, mean_return / 500.0))
    if family == "acrobot":
        return min(1.0, max(0.0, (mean_return + 500.0) / 400.0))
    raise ValueError(f"not an RL family: {family}")


def parameter_match_width(dimension: int, target_parameters: int) -> int:
    # Two affine layers: d*w+w + w*d+d.
    width = max(1, math.ceil((target_parameters - dimension) / (2 * dimension + 1)))
    return width

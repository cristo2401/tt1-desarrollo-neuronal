"""Organismo task-aware con periferia específica y plasticidad central compartida."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class FamilySpec:
    name: str
    input_features: int
    classes: int


@dataclass(frozen=True, slots=True)
class BranchSpec:
    branch_id: str
    width: int
    birth_stage: int


class SharedResidualBranch(nn.Module):
    def __init__(self, latent: int, width: int) -> None:
        super().__init__()
        self.hidden = nn.Linear(latent, width)
        self.output = nn.Linear(width, latent)
        nn.init.kaiming_uniform_(self.hidden.weight, nonlinearity="relu")
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, values: Tensor) -> Tensor:
        return cast(Tensor, self.output(torch.relu(self.hidden(values))))


class HeterogeneousOrganism(nn.Module):
    def __init__(self, latent_width: int, *, isolated: bool = False) -> None:
        super().__init__()
        if latent_width <= 0:
            raise ValueError("latent width must be positive")
        self.latent_width = latent_width
        self.isolated = isolated
        self.adapters = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        self.shared_core = nn.Linear(latent_width, latent_width)
        self.isolated_cores = nn.ModuleDict()
        self.branches = nn.ModuleList()
        self.family_specs: list[FamilySpec] = []
        self.branch_specs: list[BranchSpec] = []
        self._disabled: set[int] = set()
        self._serial = 0

    def add_family(self, name: str, input_features: int, classes: int) -> FamilySpec:
        if name in self.adapters:
            raise ValueError(f"family {name!r} already exists")
        if min(input_features, classes) <= 0:
            raise ValueError("family dimensions must be positive")
        spec = FamilySpec(name, input_features, classes)
        self.family_specs.append(spec)
        self.adapters[name] = nn.Linear(input_features, self.latent_width)
        self.heads[name] = nn.Linear(self.latent_width, classes)
        if self.isolated:
            self.isolated_cores[name] = nn.Linear(self.latent_width, self.latent_width)
        return spec

    def forward(self, family: str, inputs: Tensor) -> Tensor:
        if family not in self.adapters:
            raise KeyError(f"unknown family {family!r}")
        encoded = torch.relu(self.adapters[family](inputs))
        if self.isolated:
            hidden = encoded + torch.relu(self.isolated_cores[family](encoded))
        else:
            hidden = encoded + torch.relu(self.shared_core(encoded))
            for index, branch in enumerate(self.branches):
                if index not in self._disabled:
                    hidden = hidden + branch(encoded)
        return cast(Tensor, self.heads[family](hidden))

    def add_branch(self, width: int, birth_stage: int) -> tuple[BranchSpec, SharedResidualBranch]:
        if self.isolated:
            raise RuntimeError("isolated oracle cannot add a shared branch")
        spec = BranchSpec(f"shared-{self._serial:03d}-s{birth_stage}-w{width}", width, birth_stage)
        self._serial += 1
        branch = SharedResidualBranch(self.latent_width, width)
        self.branches.append(branch)
        self.branch_specs.append(spec)
        return spec, branch

    def disable_branch(self, index: int, disabled: bool) -> None:
        if not 0 <= index < len(self.branches):
            raise IndexError("branch index out of range")
        if disabled:
            self._disabled.add(index)
        else:
            self._disabled.discard(index)

    def remove_branch(self, index: int) -> tuple[BranchSpec, dict[str, Tensor]]:
        if self._disabled and self._disabled != {index}:
            raise RuntimeError("unrelated branch disabled during removal")
        spec = self.branch_specs.pop(index)
        branch = self.branches[index]
        state = {key: value.detach().cpu().clone() for key, value in branch.state_dict().items()}
        del self.branches[index]
        self._disabled.clear()
        return spec, state

    def freeze_shared(self) -> None:
        for parameter in self.shared_core.parameters():
            parameter.requires_grad_(False)
        for branch in self.branches:
            for parameter in branch.parameters():
                parameter.requires_grad_(False)

    @property
    def active_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def parameter_breakdown(self) -> dict[str, int]:
        peripheral = sum(
            parameter.numel()
            for module in (self.adapters, self.heads)
            for parameter in module.parameters()
        )
        shared = sum(parameter.numel() for parameter in self.shared_core.parameters())
        shared += sum(parameter.numel() for parameter in self.branches.parameters())
        isolated = sum(parameter.numel() for parameter in self.isolated_cores.parameters())
        return {"peripheral": peripheral, "shared": shared, "isolated": isolated}

    def macs_per_example(self, family: str) -> int:
        spec = next(item for item in self.family_specs if item.name == family)
        value = spec.input_features * self.latent_width + self.latent_width * spec.classes
        value += self.latent_width * self.latent_width
        if not self.isolated:
            value += sum(
                2 * self.latent_width * branch.width for branch in self.branch_specs
            )
        return value

    def architecture(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "latent_width": self.latent_width,
            "isolated": self.isolated,
            "families": [asdict(item) for item in self.family_specs],
            "branches": [asdict(item) for item in self.branch_specs],
            "parameters": self.active_parameters,
            "breakdown": self.parameter_breakdown(),
        }
        return {**base, "hash": hashlib.sha256(repr(base).encode()).hexdigest()}


def build_from_architecture(payload: dict[str, Any]) -> HeterogeneousOrganism:
    model = HeterogeneousOrganism(
        int(payload["latent_width"]), isolated=bool(payload["isolated"])
    )
    for raw in payload.get("families", []):
        model.add_family(str(raw["name"]), int(raw["input_features"]), int(raw["classes"]))
    for raw in payload.get("branches", []):
        model.add_branch(int(raw["width"]), int(raw["birth_stage"]))
        model.branch_specs[-1] = BranchSpec(
            str(raw["branch_id"]), int(raw["width"]), int(raw["birth_stage"])
        )
        serial = int(str(raw["branch_id"]).split("-")[1])
        model._serial = max(model._serial, serial + 1)
    return model


def clone_model(model: HeterogeneousOrganism, device: torch.device) -> HeterogeneousOrganism:
    clone = build_from_architecture(model.architecture()).to(device)
    clone.load_state_dict(model.state_dict(), strict=True)
    return clone


def tensor_state_sha256(state: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()

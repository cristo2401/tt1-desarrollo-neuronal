"""MLP con ramas residuales de logits insertables sin cambiar la función."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class BranchSpec:
    branch_id: str
    width: int
    birth_task: int

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


class LogitBranch(nn.Module):
    def __init__(self, input_features: int, width: int, classes: int) -> None:
        super().__init__()
        self.hidden = nn.Linear(input_features, width)
        self.output = nn.Linear(width, classes)
        nn.init.kaiming_uniform_(self.hidden.weight, nonlinearity="relu")
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.output(torch.relu(self.hidden(inputs))))


class ExpandableBranchMLP(nn.Module):
    def __init__(self, input_features: int, core_width: int, classes: int) -> None:
        super().__init__()
        if min(input_features, core_width, classes) <= 0:
            raise ValueError("model dimensions must be positive")
        self.input_features = input_features
        self.core_width = core_width
        self.classes = classes
        self.core_hidden = nn.Linear(input_features, core_width)
        self.core_output = nn.Linear(core_width, classes)
        self.branches = nn.ModuleList()
        self.branch_specs: list[BranchSpec] = []
        self._disabled: set[int] = set()
        self._branch_serial = 0

    def forward(self, inputs: Tensor) -> Tensor:
        logits = self.core_output(torch.relu(self.core_hidden(inputs)))
        for index, branch in enumerate(self.branches):
            if index not in self._disabled:
                logits = logits + branch(inputs)
        return cast(Tensor, logits)

    def add_branch(self, width: int, birth_task: int) -> tuple[BranchSpec, LogitBranch]:
        branch_id = f"branch-{self._branch_serial:03d}-t{birth_task}-w{width}"
        self._branch_serial += 1
        spec = BranchSpec(branch_id, width, birth_task)
        branch = LogitBranch(self.input_features, width, self.classes)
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
        if not 0 <= index < len(self.branches):
            raise IndexError("branch index out of range")
        if self._disabled and self._disabled != {index}:
            raise RuntimeError("cannot remove while unrelated branches are disabled")
        spec = self.branch_specs.pop(index)
        branch = self.branches[index]
        state = {key: value.detach().cpu().clone() for key, value in branch.state_dict().items()}
        del self.branches[index]
        self._disabled.clear()
        return spec, state

    @property
    def active_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    @property
    def forward_macs_per_example(self) -> int:
        core = self.input_features * self.core_width + self.core_width * self.classes
        branches = sum(
            self.input_features * spec.width + spec.width * self.classes
            for spec in self.branch_specs
        )
        return core + branches

    def architecture(self) -> dict[str, Any]:
        payload = {
            "input_features": self.input_features,
            "core_width": self.core_width,
            "classes": self.classes,
            "branches": [item.to_dict() for item in self.branch_specs],
            "parameters": self.active_parameters,
            "forward_macs_per_example": self.forward_macs_per_example,
        }
        encoded = repr(payload).encode("utf-8")
        return {**payload, "hash": hashlib.sha256(encoded).hexdigest()}


def build_from_architecture(payload: dict[str, Any]) -> ExpandableBranchMLP:
    model = ExpandableBranchMLP(
        int(payload["input_features"]),
        int(payload["core_width"]),
        int(payload["classes"]),
    )
    for raw in payload.get("branches", []):
        values = dict(raw)
        model.add_branch(int(values["width"]), int(values["birth_task"]))
        model.branch_specs[-1] = BranchSpec(
            str(values["branch_id"]), int(values["width"]), int(values["birth_task"])
        )
        try:
            serial = int(str(values["branch_id"]).split("-")[1])
        except (IndexError, ValueError) as error:
            raise ValueError("invalid checkpoint branch ID") from error
        model._branch_serial = max(model._branch_serial, serial + 1)
    return model


def tensor_state_sha256(state: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def clone_model(model: ExpandableBranchMLP, device: torch.device) -> ExpandableBranchMLP:
    clone = build_from_architecture(model.architecture()).to(device)
    clone.load_state_dict(model.state_dict(), strict=True)
    return clone

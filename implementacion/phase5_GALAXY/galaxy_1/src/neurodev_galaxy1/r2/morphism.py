"""Function-preserving implantation states and bounded morphism receipts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor, nn

from .integrity import state_sha256
from .runtime import ExecutionResult, ReferenceInterpreter


class ImplantationMode(StrEnum):
    DORMANT = "DORMANT"
    SHADOW = "SHADOW"
    ACTIVE = "ACTIVE"


class MorphismKind(StrEnum):
    ADD_DORMANT_BRANCH = "ADD_DORMANT_BRANCH"
    INSERT_IDENTITY = "INSERT_IDENTITY"
    WIDEN_LINEAR_PAIR = "WIDEN_LINEAR_PAIR"
    ZERO_EXTEND_STATE = "ZERO_EXTEND_STATE"


class Exactness(StrEnum):
    BIT_EXACT_BYPASS_T0 = "BIT_EXACT_BYPASS_T0"
    FORWARD_NUMERIC_T0 = "FORWARD_NUMERIC_T0"
    STATE_TRACE_EXACT = "STATE_TRACE_EXACT"


@dataclass(frozen=True, slots=True)
class MorphismPlan:
    kind: MorphismKind
    source_program_sha256: str
    target_program_sha256: str
    exactness: Exactness
    optimizer_policy: str
    state_policy: str

    def sha256(self) -> str:
        return state_sha256(self)


@dataclass(frozen=True, slots=True)
class ImplantationResult:
    output: Tensor
    next_state: dict[str, Tensor]
    mode: ImplantationMode
    branch_executed: bool
    state_writes_committed: int
    shadow_output: Tensor | None = None


class NeutralImplant(nn.Module):
    """Three-state candidate wrapper with a true non-executing DORMANT bypass."""

    def __init__(
        self,
        parent: nn.Module,
        candidate: ReferenceInterpreter,
        *,
        mode: ImplantationMode = ImplantationMode.DORMANT,
    ) -> None:
        super().__init__()
        self.parent = parent
        self.candidate = candidate
        self.mode = mode
        self.active_gain = nn.Parameter(torch.zeros(()))

    def set_mode(self, mode: ImplantationMode) -> None:
        self.mode = mode

    def forward(
        self,
        inputs: Tensor,
        state: Mapping[str, Tensor] | None = None,
    ) -> ImplantationResult:
        parent_output = self.parent(inputs)
        if not isinstance(parent_output, Tensor):
            raise TypeError("NeutralImplant parent must return a Tensor")
        inherited_state = {} if state is None else dict(state)
        if self.mode is ImplantationMode.DORMANT:
            return ImplantationResult(
                parent_output,
                inherited_state,
                self.mode,
                branch_executed=False,
                state_writes_committed=0,
            )
        branch: ExecutionResult = self.candidate(
            parent_output,
            inherited_state,
            frozen=False,
            require_finite=True,
        )
        if self.mode is ImplantationMode.SHADOW:
            return ImplantationResult(
                parent_output,
                inherited_state,
                self.mode,
                branch_executed=True,
                state_writes_committed=0,
                shadow_output=branch.output,
            )
        delta = branch.output - parent_output
        output = parent_output + torch.tanh(self.active_gain) * delta
        return ImplantationResult(
            output,
            branch.next_state,
            self.mode,
            branch_executed=True,
            state_writes_committed=branch.state_writes,
        )


@dataclass(frozen=True, slots=True)
class LinearWideningReceipt:
    source_width: int
    target_width: int
    replication: tuple[int, ...]
    source_sha256: str
    target_sha256: str
    exactness: Exactness = Exactness.FORWARD_NUMERIC_T0


def widen_linear_pair(
    incoming: nn.Linear,
    outgoing: nn.Linear,
    *,
    target_width: int,
) -> tuple[nn.Linear, nn.Linear, LinearWideningReceipt]:
    """Deterministic Net2Wider-style transform for an adjacent Linear pair."""

    if incoming.out_features != outgoing.in_features:
        raise ValueError("linear pair has incompatible hidden widths")
    source_width = incoming.out_features
    if target_width <= source_width:
        raise ValueError("target_width must strictly widen the hidden representation")
    replication = tuple(index % source_width for index in range(target_width))
    indices = torch.tensor(replication, device=incoming.weight.device)
    counts = torch.bincount(indices, minlength=source_width).to(incoming.weight)
    first = nn.Linear(
        incoming.in_features,
        target_width,
        bias=incoming.bias is not None,
        device=incoming.weight.device,
        dtype=incoming.weight.dtype,
    )
    second = nn.Linear(
        target_width,
        outgoing.out_features,
        bias=outgoing.bias is not None,
        device=outgoing.weight.device,
        dtype=outgoing.weight.dtype,
    )
    with torch.no_grad():
        first.weight.copy_(incoming.weight[indices])
        if incoming.bias is not None and first.bias is not None:
            first.bias.copy_(incoming.bias[indices])
        second.weight.copy_(outgoing.weight[:, indices] / counts[indices])
        if outgoing.bias is not None and second.bias is not None:
            second.bias.copy_(outgoing.bias)
    source_hash = state_sha256(
        {"incoming": incoming.state_dict(), "outgoing": outgoing.state_dict()}
    )
    target_hash = state_sha256({"incoming": first.state_dict(), "outgoing": second.state_dict()})
    return (
        first,
        second,
        LinearWideningReceipt(
            source_width,
            target_width,
            replication,
            source_hash,
            target_hash,
        ),
    )


def identity_linear(width: int, *, dtype: torch.dtype = torch.float32) -> nn.Linear:
    if width < 1:
        raise ValueError("identity width must be positive")
    layer = nn.Linear(width, width, bias=True, dtype=dtype)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(width, dtype=dtype))
        layer.bias.zero_()
    return layer


def zero_extend_state(value: Tensor, target_width: int) -> Tensor:
    if value.ndim < 1 or target_width <= value.shape[-1]:
        raise ValueError("zero extension must increase the final state dimension")
    extension = value.new_zeros(value.shape[:-1] + (target_width - value.shape[-1],))
    return torch.cat((value, extension), dim=-1)

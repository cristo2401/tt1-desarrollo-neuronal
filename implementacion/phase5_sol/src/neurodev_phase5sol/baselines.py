"""Static, target-blind controls for the :mod:`PrimitiveArena` interface.

The controls deliberately consume the same public tensors as an Arena model,
but have no task/program identifier and never inspect ``target``.  Architecture
selection lives in :mod:`neurodev_phase5sol.resource_match`; this module only
defines the candidate family and the T=1 compute sham.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from typing import Final, cast

import torch
from torch import Tensor, nn

from neurodev_phase5sol.model import (
    CompatibilityRecycler,
    RecyclerOutput,
    hard_compatibility_mask,
)
from neurodev_phase5sol.primitives import PrimitiveBatch

ARENA_INPUT_KEYS: Final = (
    "data",
    "data_mask",
    "data_kind",
    "instructions",
    "instruction_mask",
)


@dataclass(frozen=True, slots=True)
class ArenaInputSpec:
    """Shape-only contract for a batched ``PrimitiveArena`` sample.

    The static control uses the same canonical sequence exposed to the SOL Arena
    interface: instruction features, the operand selected by each instruction,
    and the active-step mask.  Redundant type/mask tensors remain contract-
    checked but are not appended as an informational advantage.
    """

    max_inputs: int
    vector_dimension: int
    max_steps: int
    instruction_width: int
    kind_cardinality: int = 3
    outputs: int = 2

    def __post_init__(self) -> None:
        dimensions = (
            self.max_inputs,
            self.vector_dimension,
            self.max_steps,
            self.instruction_width,
            self.kind_cardinality,
            self.outputs,
        )
        if any(value < 1 for value in dimensions):
            raise ValueError("Arena input dimensions must be positive")
        if self.instruction_width <= self.max_inputs:
            raise ValueError("instruction width must include a final data-reference block")

    @classmethod
    def from_sample(cls, sample: Mapping[str, Tensor]) -> ArenaInputSpec:
        """Infer a spec from one unbatched Arena sample, excluding its target."""

        missing = set(ARENA_INPUT_KEYS) - set(sample)
        if missing:
            raise ValueError(f"Arena sample is missing inputs: {sorted(missing)}")
        data = sample["data"]
        instructions = sample["instructions"]
        if data.ndim != 2 or instructions.ndim != 2:
            raise ValueError("from_sample expects unbatched Arena tensors")
        spec = cls(
            max_inputs=data.shape[0],
            vector_dimension=data.shape[1],
            max_steps=instructions.shape[0],
            instruction_width=instructions.shape[1],
        )
        spec.validate(sample, batched=False)
        return spec

    @property
    def feature_count(self) -> int:
        return self.max_steps * (self.instruction_width + self.vector_dimension + 1)

    @property
    def data_reference_offset(self) -> int:
        """The Arena instruction schema places data references in its final block."""

        return self.instruction_width - self.max_inputs

    def validate(self, inputs: Mapping[str, Tensor], *, batched: bool = True) -> None:
        missing = set(ARENA_INPUT_KEYS) - set(inputs)
        if missing:
            raise ValueError(f"Arena batch is missing inputs: {sorted(missing)}")
        prefix = (-1,) if batched else ()
        expected = {
            "data": (*prefix, self.max_inputs, self.vector_dimension),
            "data_mask": (*prefix, self.max_inputs),
            "data_kind": (*prefix, self.max_inputs),
            "instructions": (*prefix, self.max_steps, self.instruction_width),
            "instruction_mask": (*prefix, self.max_steps),
        }
        batch_size: int | None = None
        for name, shape in expected.items():
            tensor = inputs[name]
            if batched:
                if tensor.ndim != len(shape) or tuple(tensor.shape[1:]) != shape[1:]:
                    raise ValueError(f"{name} does not match the batched Arena shape")
                if batch_size is None:
                    batch_size = tensor.shape[0]
                elif tensor.shape[0] != batch_size:
                    raise ValueError("Arena tensors disagree on batch size")
            elif tuple(tensor.shape) != shape:
                raise ValueError(f"{name} does not match the unbatched Arena shape")
        if batched and (batch_size is None or batch_size < 1):
            raise ValueError("Arena batches must contain at least one example")
        kinds = inputs["data_kind"]
        if kinds.is_floating_point() or kinds.dtype is torch.bool:
            raise ValueError("data_kind must use an integer dtype")
        if bool(((kinds < 0) | (kinds >= self.kind_cardinality)).any()):
            raise ValueError("data_kind contains an out-of-contract type code")
        for name in ("data", "instructions"):
            tensor = inputs[name]
            if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"{name} must be finite and floating point")

    def to_dict(self) -> dict[str, object]:
        return {
            "max_inputs": self.max_inputs,
            "vector_dimension": self.vector_dimension,
            "max_steps": self.max_steps,
            "instruction_width": self.instruction_width,
            "kind_cardinality": self.kind_cardinality,
            "outputs": self.outputs,
            "feature_count": self.feature_count,
            "representation": "instructions+referenced_operand+active_mask",
            "contains_program_id": False,
            "contains_target": False,
        }

    def dummy_batch(self, batch_size: int = 1) -> dict[str, Tensor]:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        return {
            "data": torch.zeros(
                batch_size, self.max_inputs, self.vector_dimension
            ),
            "data_mask": torch.ones(batch_size, self.max_inputs, dtype=torch.bool),
            "data_kind": torch.zeros(batch_size, self.max_inputs, dtype=torch.long),
            "instructions": torch.zeros(
                batch_size, self.max_steps, self.instruction_width
            ),
            "instruction_mask": torch.ones(
                batch_size, self.max_steps, dtype=torch.bool
            ),
        }


class StaticArenaBaseline(nn.Module):
    """Plain fixed-depth MLP over the complete public Arena representation."""

    def __init__(self, spec: ArenaInputSpec, *, width: int, depth: int) -> None:
        super().__init__()
        if width < 1 or depth < 1:
            raise ValueError("static width and depth must be positive")
        self.spec = spec
        self.width = width
        self.depth = depth
        dimensions = [spec.feature_count, *([width] * depth), spec.outputs]
        self.layers = nn.ModuleList(
            nn.Linear(source, destination)
            for source, destination in pairwise(dimensions)
        )

    def forward(self, inputs: Mapping[str, Tensor]) -> Tensor:
        self.spec.validate(inputs)
        data = inputs["data"]
        dtype = data.dtype
        instructions = inputs["instructions"].to(dtype=dtype)
        references = instructions[..., self.spec.data_reference_offset :]
        operand_values = references @ data
        active = inputs["instruction_mask"].to(dtype=dtype).unsqueeze(-1)
        features = torch.cat((instructions, operand_values, active), dim=-1).flatten(
            start_dim=1
        )
        hidden = features
        for layer in self.layers[:-1]:
            hidden = torch.nn.functional.gelu(layer(hidden))
        return cast(Tensor, self.layers[-1](hidden))

    @property
    def analytic_parameter_count(self) -> int:
        dimensions = [self.spec.feature_count, *([self.width] * self.depth), self.spec.outputs]
        return sum(
            source * destination + destination
            for source, destination in pairwise(dimensions)
        )

    def analytic_forward_macs(self, batch_size: int = 1) -> int:
        """Linear multiply-accumulates; activation and concatenation costs excluded."""

        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        dimensions = [self.spec.feature_count, *([self.width] * self.depth), self.spec.outputs]
        per_example = sum(
            source * destination
            for source, destination in pairwise(dimensions)
        )
        return batch_size * per_example

    def architecture(self) -> dict[str, object]:
        return {
            "family": "STATIC_ARENA_MLP",
            "width": self.width,
            "depth": self.depth,
            "input": self.spec.to_dict(),
            "allocated_parameters": self.analytic_parameter_count,
            "selection_uses_performance": False,
        }


@dataclass(frozen=True, slots=True)
class ShamT1Audit:
    useful_iterations: int
    sham_iterations: int
    sham_forward_executed: bool
    sham_has_gradient_path: bool
    maximum_replay_delta: float

    def to_dict(self) -> dict[str, object]:
        return {
            "useful_iterations": self.useful_iterations,
            "sham_iterations": self.sham_iterations,
            "sham_forward_executed": self.sham_forward_executed,
            "sham_has_gradient_path": self.sham_has_gradient_path,
            "maximum_replay_delta": self.maximum_replay_delta,
        }


class T1ShamRecycler(nn.Module):
    """Execute one useful and one gradient-free sham T=1 recycler pass.

    The sham pass uses the same weights and inputs, and its result is discarded.
    It therefore preserves *forward* recycler MACs relative to a shared-weight T=2
    call.  It intentionally does not claim equal backward compute: the sham has no
    gradient path and cannot affect logits or parameters.
    """

    def __init__(self, recycler: CompatibilityRecycler) -> None:
        super().__init__()
        if recycler.iterations != 1:
            raise ValueError("T1ShamRecycler requires a recycler configured with T=1")
        self.recycler = recycler
        self.last_audit: ShamT1Audit | None = None

    def forward(self, primitives: PrimitiveBatch) -> RecyclerOutput:
        useful = cast(RecyclerOutput, self.recycler(primitives))
        with torch.no_grad():
            sham_values = self._sham_iteration(primitives)
        maximum_delta = float((useful.values.detach() - sham_values).abs().max().item())
        if not math.isfinite(maximum_delta):
            raise RuntimeError("sham replay produced a non-finite difference")
        self.last_audit = ShamT1Audit(
            useful_iterations=1,
            sham_iterations=1,
            sham_forward_executed=True,
            sham_has_gradient_path=False,
            maximum_replay_delta=maximum_delta,
        )
        return useful

    def _sham_iteration(self, primitives: PrimitiveBatch) -> Tensor:
        """Replay exactly an iteration body, excluding per-call terminal audit work."""

        base = primitives.values
        hard_mask = hard_compatibility_mask(primitives)
        enriched = self.recycler._enriched(primitives, base)
        normalized = cast(Tensor, self.recycler.norm(enriched))
        attention, _, _ = self.recycler._attention(normalized, hard_mask)
        prediction_error = base - self.recycler.reconstruction(base)
        step = (
            torch.sigmoid(self.recycler.attention_gate) * self.recycler.output(attention)
            + torch.sigmoid(self.recycler.feedback_gate)
            * self.recycler.feedback(prediction_error)
        )
        step = step * primitives.valid.unsqueeze(-1).to(dtype=step.dtype)
        result = self.recycler.algebra({"base": base, "residual": step})
        candidate = cast(Tensor, result["output"])
        valid = primitives.valid.unsqueeze(-1).to(dtype=base.dtype)
        denominator = valid.sum(dim=(1, 2)).clamp_min(1.0) * self.recycler.dimension
        error_rms = torch.sqrt(
            (prediction_error.square() * valid).sum(dim=(1, 2)) / denominator
            + 1.0e-12
        )
        candidate_rms = torch.sqrt(
            ((candidate - base).square() * valid).sum(dim=(1, 2)) / denominator
            + 1.0e-12
        )
        controller_features = torch.stack((error_rms, candidate_rms), dim=-1).to(
            dtype=self.recycler.continue_controller.weight.dtype
        )
        # La salida se descarta: sólo iguala el cómputo forward del controlador
        # de continuación que una segunda iteración T2 sí ejecutaría.
        _ = self.recycler.continue_controller(controller_features)
        return candidate


__all__ = [
    "ARENA_INPUT_KEYS",
    "ArenaInputSpec",
    "ShamT1Audit",
    "StaticArenaBaseline",
    "T1ShamRecycler",
]

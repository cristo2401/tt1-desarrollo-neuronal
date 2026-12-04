"""Biblioteca fija de habilidades residentes shape-preserving [B, 8, 48]."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import torch
from neurodev_phase5sol.primitives import PrimitiveBatch, PrimitiveLayout
from torch import Tensor, nn
from torch.nn import functional

from .contracts import (
    GRID_HEIGHT,
    GRID_WIDTH,
    MODEL_DIMENSION,
    EpisodicMemoryState,
    SkillABI,
    SkillKind,
    SkillResult,
    batch_layout,
    mask_delta,
    validate_primitive_batch,
    validate_skill_batch,
)


class SkillModule(nn.Module, ABC):
    """Interfaz comun: una habilidad produce un delta, nunca muta el banco."""

    @abstractmethod
    def forward(
        self,
        batch: PrimitiveBatch,
        prototypes: Tensor | None = None,
        memory_state: EpisodicMemoryState | None = None,
    ) -> SkillResult:
        raise NotImplementedError


class IdentitySkill(SkillModule):
    """Conservacion exacta de valor: el delta es cero bit a bit."""

    def forward(
        self,
        batch: PrimitiveBatch,
        prototypes: Tensor | None = None,
        memory_state: EpisodicMemoryState | None = None,
    ) -> SkillResult:
        del prototypes, memory_state
        return SkillResult(delta=torch.zeros_like(batch.values))


class BottleneckResidualSkill(SkillModule):
    def __init__(self, bottleneck_dimension: int) -> None:
        super().__init__()
        if not 1 <= bottleneck_dimension < MODEL_DIMENSION:
            raise ValueError("bottleneck dimension must lie in [1, 47]")
        self.norm = nn.LayerNorm(MODEL_DIMENSION)
        self.down = nn.Linear(MODEL_DIMENSION, bottleneck_dimension)
        self.up = nn.Linear(bottleneck_dimension, MODEL_DIMENSION)

    def forward(
        self,
        batch: PrimitiveBatch,
        prototypes: Tensor | None = None,
        memory_state: EpisodicMemoryState | None = None,
    ) -> SkillResult:
        del prototypes, memory_state
        values = _masked_values(batch)
        delta = self.up(functional.gelu(self.down(self.norm(values))))
        return _masked_result(delta, batch)


class CausalConv1dSkill(SkillModule):
    """Convolucion temporal con padding solo a la izquierda."""

    def __init__(self, kernel_size: int = 3) -> None:
        super().__init__()
        if kernel_size < 2:
            raise ValueError("causal convolution kernel must be at least two")
        self.kernel_size = kernel_size
        self.norm = nn.LayerNorm(MODEL_DIMENSION)
        self.conv = nn.Conv1d(
            MODEL_DIMENSION,
            MODEL_DIMENSION,
            kernel_size=kernel_size,
            padding=0,
        )

    def forward(
        self,
        batch: PrimitiveBatch,
        prototypes: Tensor | None = None,
        memory_state: EpisodicMemoryState | None = None,
    ) -> SkillResult:
        del prototypes, memory_state
        values = mask_delta(self.norm(_masked_values(batch)), batch).transpose(1, 2)
        padded = functional.pad(values, (self.kernel_size - 1, 0))
        delta = self.conv(padded).transpose(1, 2)
        return _masked_result(delta, batch)


class GridConv2dSkill(SkillModule):
    """Convolucion espacial verdadera sobre la grilla canonica 2x4."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(MODEL_DIMENSION)
        self.spatial = nn.Conv2d(MODEL_DIMENSION, MODEL_DIMENSION, kernel_size=3, padding=1)
        self.output = nn.Conv2d(MODEL_DIMENSION, MODEL_DIMENSION, kernel_size=1)

    def forward(
        self,
        batch: PrimitiveBatch,
        prototypes: Tensor | None = None,
        memory_state: EpisodicMemoryState | None = None,
    ) -> SkillResult:
        del prototypes, memory_state
        batch_size = batch.batch_size
        values = mask_delta(self.norm(_masked_values(batch)), batch)
        grid = values.reshape(batch_size, GRID_HEIGHT, GRID_WIDTH, MODEL_DIMENSION)
        grid = grid.permute(0, 3, 1, 2).contiguous()
        delta = self.output(functional.gelu(self.spatial(grid)))
        delta = delta.permute(0, 2, 3, 1).reshape_as(batch.values)
        return _masked_result(delta, batch)


class _AttentionSkill(SkillModule):
    def __init__(self, *, heads: int, causal: bool) -> None:
        super().__init__()
        if heads < 1 or MODEL_DIMENSION % heads != 0:
            raise ValueError("attention heads must divide 48")
        self.heads = heads
        self.head_dimension = MODEL_DIMENSION // heads
        self.causal = causal
        self.norm = nn.LayerNorm(MODEL_DIMENSION)
        self.query = nn.Linear(MODEL_DIMENSION, MODEL_DIMENSION)
        self.key = nn.Linear(MODEL_DIMENSION, MODEL_DIMENSION)
        self.value = nn.Linear(MODEL_DIMENSION, MODEL_DIMENSION)
        self.output = nn.Linear(MODEL_DIMENSION, MODEL_DIMENSION)

    def forward(
        self,
        batch: PrimitiveBatch,
        prototypes: Tensor | None = None,
        memory_state: EpisodicMemoryState | None = None,
    ) -> SkillResult:
        del prototypes, memory_state
        values = self.norm(_masked_values(batch))
        query = self._split_heads(self.query(values))
        key = self._split_heads(self.key(values))
        value = self._split_heads(self.value(values))
        scores = torch.matmul(query, key.transpose(-2, -1))
        scores = scores / math.sqrt(float(self.head_dimension))

        query_valid = batch.valid[:, None, :, None]
        key_valid = batch.valid[:, None, None, :]
        allowed = query_valid & key_valid
        if self.causal:
            tokens = batch.token_count
            causal = torch.ones(
                (tokens, tokens), dtype=torch.bool, device=batch.values.device
            ).tril()
            allowed = allowed & causal[None, None, :, :]

        minimum = torch.finfo(scores.dtype).min
        probabilities = torch.softmax(scores.masked_fill(~allowed, minimum), dim=-1)
        probabilities = torch.where(allowed, probabilities, 0.0)
        normalizer = probabilities.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(probabilities.dtype).tiny
        )
        probabilities = probabilities / normalizer
        attended = torch.matmul(probabilities, value)
        attended = attended.transpose(1, 2).reshape_as(batch.values)
        return _masked_result(self.output(attended), batch)

    def _split_heads(self, values: Tensor) -> Tensor:
        shaped = values.reshape(values.shape[0], values.shape[1], self.heads, self.head_dimension)
        return shaped.transpose(1, 2)


class GlobalAttentionSkill(_AttentionSkill):
    def __init__(self, heads: int = 4) -> None:
        super().__init__(heads=heads, causal=False)


class CausalAttentionSkill(_AttentionSkill):
    def __init__(self, heads: int = 4) -> None:
        super().__init__(heads=heads, causal=True)


class GatedMemorySkill(SkillModule):
    """Memoria gated causal con estado rapido explicito y prototipos lentos."""

    def __init__(self) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(MODEL_DIMENSION)
        self.memory_norm = nn.LayerNorm(MODEL_DIMENSION)
        self.query = nn.Linear(MODEL_DIMENSION, MODEL_DIMENSION)
        self.key = nn.Linear(MODEL_DIMENSION, MODEL_DIMENSION)
        self.value = nn.Linear(MODEL_DIMENSION, MODEL_DIMENSION)
        self.gate = nn.Linear(2 * MODEL_DIMENSION, MODEL_DIMENSION)
        self.write_gate = nn.Linear(2 * MODEL_DIMENSION, MODEL_DIMENSION)
        self.write_candidate = nn.Linear(2 * MODEL_DIMENSION, MODEL_DIMENSION)
        self.output = nn.Linear(MODEL_DIMENSION, MODEL_DIMENSION)

    def forward(
        self,
        batch: PrimitiveBatch,
        prototypes: Tensor | None = None,
        memory_state: EpisodicMemoryState | None = None,
    ) -> SkillResult:
        if prototypes is None:
            raise ValueError("GATED_MEMORY requires inherited prototypes")
        if (
            prototypes.ndim != 2
            or prototypes.shape[0] < 1
            or prototypes.shape[1] != MODEL_DIMENSION
            or not prototypes.is_floating_point()
        ):
            raise ValueError("memory prototypes must be floating [slots, 48]")
        if prototypes.device != batch.values.device or prototypes.dtype != batch.values.dtype:
            raise ValueError("memory prototypes must match input device and dtype")
        if not bool(torch.isfinite(prototypes).all()):
            raise ValueError("memory prototypes must be finite")
        if memory_state is None:
            state = EpisodicMemoryState.zeros(batch.batch_size, like=batch.values).values
        else:
            if (
                memory_state.values.shape[0] != batch.batch_size
                or memory_state.values.device != batch.values.device
                or memory_state.values.dtype != batch.values.dtype
            ):
                raise ValueError("episodic memory must match input batch/device/dtype")
            state = memory_state.values

        inputs = _masked_values(batch)
        query = self.query(self.query_norm(inputs))
        memory = self.memory_norm(prototypes)
        keys = self.key(memory)
        values = self.value(memory)
        scores = torch.matmul(query, keys.transpose(0, 1))
        scores = scores / math.sqrt(float(MODEL_DIMENSION))
        weights = torch.softmax(scores, dim=-1)
        weights = weights.masked_fill(~batch.valid.unsqueeze(-1), 0.0)
        prototype_reads = torch.matmul(weights, values)

        outputs: list[Tensor] = []
        if batch_layout(batch) is PrimitiveLayout.SET:
            pooled = batch.masked_mean(inputs)
            write_input = torch.cat((pooled, state), dim=-1)
            write_gate = torch.sigmoid(self.write_gate(write_input))
            candidate = torch.tanh(self.write_candidate(write_input))
            state = (1.0 - write_gate) * state + write_gate * candidate
            for token_index in range(batch.token_count):
                token = inputs[:, token_index]
                prototype_read = prototype_reads[:, token_index]
                read_gate = torch.sigmoid(self.gate(torch.cat((token, prototype_read), dim=-1)))
                outputs.append(self.output(read_gate * (state + prototype_read)))
        else:
            for token_index in range(batch.token_count):
                token = inputs[:, token_index]
                valid = batch.valid[:, token_index : token_index + 1]
                write_input = torch.cat((token, state), dim=-1)
                write_gate = torch.sigmoid(self.write_gate(write_input))
                candidate = torch.tanh(self.write_candidate(write_input))
                proposed = (1.0 - write_gate) * state + write_gate * candidate
                state = torch.where(valid, proposed, state)

                prototype_read = prototype_reads[:, token_index]
                read_gate = torch.sigmoid(self.gate(torch.cat((token, prototype_read), dim=-1)))
                outputs.append(self.output(read_gate * (state + prototype_read)))
        delta = torch.stack(outputs, dim=1)
        return _masked_result(
            delta,
            batch,
            read_weights=weights,
            next_memory=EpisodicMemoryState(state),
        )


class SkillLibrary(nn.Module):
    """Banco residente fijo: todas las habilidades existen desde ``__init__``."""

    def __init__(
        self,
        abi: SkillABI | None = None,
    ) -> None:
        super().__init__()
        self.abi = SkillABI.reference() if abi is None else abi
        self.modules_by_kind = nn.ModuleDict(
            {
                SkillKind.IDENTITY.value: IdentitySkill(),
                SkillKind.BOTTLENECK_RESIDUAL.value: BottleneckResidualSkill(
                    self.abi.bottleneck_dimension
                ),
                SkillKind.CAUSAL_CONV1D.value: CausalConv1dSkill(self.abi.causal_kernel_size),
                SkillKind.GRID_CONV2D.value: GridConv2dSkill(),
                SkillKind.GLOBAL_ATTENTION.value: GlobalAttentionSkill(self.abi.attention_heads),
                SkillKind.CAUSAL_ATTENTION.value: CausalAttentionSkill(self.abi.attention_heads),
                SkillKind.GATED_MEMORY.value: GatedMemorySkill(),
            }
        )
        if tuple(self.modules_by_kind) != tuple(kind.value for kind in SkillKind):
            raise RuntimeError("resident skill bank does not match the ABI")

    @property
    def kinds(self) -> tuple[SkillKind, ...]:
        return tuple(SkillKind)

    def compatible_kinds(self, batch: PrimitiveBatch) -> tuple[SkillKind, ...]:
        validate_primitive_batch(batch)
        layout = batch_layout(batch)
        return tuple(
            kind for kind in SkillKind if layout in self.abi.descriptor(kind).allowed_layouts
        )

    def forward(
        self,
        kind: SkillKind,
        batch: PrimitiveBatch,
        prototypes: Tensor | None = None,
        memory_state: EpisodicMemoryState | None = None,
    ) -> SkillResult:
        validate_skill_batch(self.abi, kind, batch)
        if memory_state is not None and kind is not SkillKind.GATED_MEMORY:
            raise ValueError("episodic memory can only be passed to GATED_MEMORY")
        module = self.modules_by_kind[kind.value]
        if not isinstance(module, SkillModule):
            raise TypeError(f"resident module for {kind.value} violates SkillModule")
        result = module.forward(batch, prototypes, memory_state)
        if tuple(result.delta.shape) != tuple(batch.values.shape):
            raise RuntimeError(f"{kind.value} changed the fixed tensor shape")
        invalid = ~batch.valid.unsqueeze(-1).expand_as(result.delta)
        if bool((result.delta[invalid] != 0.0).any()):
            raise RuntimeError(f"{kind.value} emitted nonzero invalid primitives")
        return result

    def implant(
        self,
        kind: SkillKind,
        batch: PrimitiveBatch,
        prototypes: Tensor | None = None,
        *,
        gain: float | Tensor = 1.0,
    ) -> PrimitiveBatch:
        result = self(kind, batch, prototypes)
        if isinstance(gain, Tensor) and not bool(torch.isfinite(gain).all()):
            raise ValueError("implantation gain must be finite")
        if isinstance(gain, float) and not math.isfinite(gain):
            raise ValueError("implantation gain must be finite")
        candidate = batch.values + result.delta * gain
        values = torch.where(batch.valid.unsqueeze(-1), candidate, batch.values)
        return batch.with_values(values)


def _masked_values(batch: PrimitiveBatch) -> Tensor:
    return batch.values.masked_fill(~batch.valid.unsqueeze(-1), 0.0)


def _masked_result(
    delta: Tensor,
    batch: PrimitiveBatch,
    *,
    read_weights: Tensor | None = None,
    next_memory: EpisodicMemoryState | None = None,
) -> SkillResult:
    masked_delta = mask_delta(delta, batch)
    if read_weights is not None:
        read_weights = read_weights.masked_fill(~batch.valid.unsqueeze(-1), 0.0)
    return SkillResult(
        delta=masked_delta,
        read_weights=read_weights,
        next_memory=next_memory,
    )

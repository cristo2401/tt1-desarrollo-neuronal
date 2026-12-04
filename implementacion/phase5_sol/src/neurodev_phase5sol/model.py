"""Organismo de tres ramas con reciclaje compatible y memoria residual acotada."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor, nn

from neurodev_phase5sol.primitives import (
    AlgebraProgram,
    CompiledAlgebraProgram,
    PrimitiveBatch,
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
    reference_gated_residual_program,
)


@dataclass(frozen=True, slots=True)
class InterfaceSpec:
    """Contrato externo; ``key`` nunca se convierte en feature de atención."""

    key: str
    input_features: int
    outputs: int
    source_type: PrimitiveSource
    layout: PrimitiveLayout
    channels: int = 1
    length: int | None = None
    height: int | None = None
    width: int | None = None

    def __post_init__(self) -> None:
        if not self.key or not self.key.isidentifier():
            raise ValueError("interface key must be an identifier")
        if self.input_features < 1 or self.outputs < 1 or self.channels < 1:
            raise ValueError("interface dimensions must be positive")
        if self.source_type is PrimitiveSource.TEMPORAL:
            if self.layout is not PrimitiveLayout.SEQUENCE or self.length is None:
                raise ValueError("temporal interfaces require SEQUENCE and length")
            if self.input_features != self.channels * self.length:
                raise ValueError("temporal geometry does not match input_features")
        if self.source_type is PrimitiveSource.VISION:
            if (
                self.layout is not PrimitiveLayout.GRID
                or self.height is None
                or self.width is None
            ):
                raise ValueError("vision interfaces require GRID, height and width")
            if self.input_features != self.channels * self.height * self.width:
                raise ValueError("vision geometry does not match input_features")
        if self.source_type is PrimitiveSource.MEMORY:
            raise ValueError("MEMORY is reserved for the internal residual bank")


class FastPhenotypeBranch(nn.Module):
    def __init__(self, input_features: int, tokens: int, dimension: int) -> None:
        super().__init__()
        self.input_features = input_features
        self.tokens = tokens
        self.dimension = dimension
        self.token_width = min(16, dimension)
        self.projection = nn.Linear(input_features, tokens * self.token_width)
        self.token_projection = nn.Linear(self.token_width, dimension)
        self.norm = nn.LayerNorm(dimension)

    def forward(self, inputs: Tensor) -> Tensor:
        values = self.projection(inputs).reshape(
            inputs.shape[0], self.tokens, self.token_width
        )
        values = self.token_projection(values)
        return cast(Tensor, self.norm(torch.nn.functional.gelu(values)))


class _LinearPattern(nn.Module):
    def __init__(self, input_features: int, tokens: int, dimension: int) -> None:
        super().__init__()
        self.tokens = tokens
        self.dimension = dimension
        self.token_width = min(16, dimension)
        self.projection = nn.Linear(input_features, tokens * self.token_width)
        self.output = nn.Linear(self.token_width, dimension)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = self.projection(inputs).reshape(
            inputs.shape[0], self.tokens, self.token_width
        )
        return cast(Tensor, self.output(torch.nn.functional.gelu(hidden)))


class _ControlPattern(nn.Module):
    def __init__(self, input_features: int, tokens: int, dimension: int) -> None:
        super().__init__()
        hidden = max(32, dimension)
        self.tokens = tokens
        self.dimension = dimension
        self.first = nn.Linear(input_features, hidden)
        self.last = nn.Linear(hidden, tokens * dimension)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = torch.nn.functional.gelu(self.first(inputs))
        return cast(
            Tensor,
            self.last(hidden).reshape(inputs.shape[0], self.tokens, self.dimension),
        )


class _TemporalPattern(nn.Module):
    def __init__(self, channels: int, length: int, tokens: int, dimension: int) -> None:
        super().__init__()
        self.channels = channels
        self.length = length
        self.first = nn.Conv1d(channels, dimension, kernel_size=5, padding=2)
        self.last = nn.Conv1d(dimension, dimension, kernel_size=3, padding=1)
        self.register_buffer(
            "pool_weights", _adaptive_pool_weights(length, tokens), persistent=False
        )
        nn.init.zeros_(self.last.weight)
        if self.last.bias is not None:
            nn.init.zeros_(self.last.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        sequence = inputs.reshape(inputs.shape[0], self.length, self.channels).transpose(1, 2)
        hidden = torch.nn.functional.gelu(self.first(sequence))
        values = self.last(hidden)
        weights = cast(Tensor, self.pool_weights).to(dtype=values.dtype)
        pooled = (values.unsqueeze(2) * weights[None, None, :, :]).sum(dim=-1)
        return cast(Tensor, pooled.transpose(1, 2))


class _VisionPattern(nn.Module):
    def __init__(
        self,
        channels: int,
        height: int,
        width: int,
        tokens: int,
        dimension: int,
    ) -> None:
        super().__init__()
        if tokens % 2:
            raise ValueError("vision pattern branch requires an even token count")
        self.channels = channels
        self.height = height
        self.width = width
        self.first = nn.Conv2d(channels, dimension, kernel_size=3, padding=1)
        self.last = nn.Conv2d(dimension, dimension, kernel_size=3, stride=2, padding=1)
        convolved_height = (height + 1) // 2
        convolved_width = (width + 1) // 2
        self.register_buffer(
            "height_pool_weights",
            _adaptive_pool_weights(convolved_height, 2),
            persistent=False,
        )
        self.register_buffer(
            "width_pool_weights",
            _adaptive_pool_weights(convolved_width, tokens // 2),
            persistent=False,
        )
        nn.init.zeros_(self.last.weight)
        if self.last.bias is not None:
            nn.init.zeros_(self.last.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        image = inputs.reshape(inputs.shape[0], self.channels, self.height, self.width)
        hidden = torch.nn.functional.gelu(self.first(image))
        values = self.last(hidden)
        width_weights = cast(Tensor, self.width_pool_weights).to(dtype=values.dtype)
        width_pooled = (
            values.unsqueeze(3) * width_weights[None, None, None, :, :]
        ).sum(dim=-1)
        height_weights = cast(Tensor, self.height_pool_weights).to(dtype=values.dtype)
        pooled = (
            width_pooled.unsqueeze(2) * height_weights[None, None, :, :, None]
        ).sum(dim=3)
        return cast(Tensor, pooled.flatten(2).transpose(1, 2))


def _adaptive_pool_weights(input_size: int, output_size: int) -> Tensor:
    """Matriz exacta de adaptive-average pooling sin atomics en backward CUDA."""

    if input_size < 1 or output_size < 1:
        raise ValueError("pool dimensions must be positive")
    weights = torch.zeros(output_size, input_size)
    for output_index in range(output_size):
        start = math.floor(output_index * input_size / output_size)
        end = math.ceil((output_index + 1) * input_size / output_size)
        weights[output_index, start:end] = 1.0 / (end - start)
    return weights


def token_coordinates(
    spec: InterfaceSpec,
    *,
    batch_size: int,
    tokens: int,
    like: Tensor,
) -> Tensor:
    """Coordenadas topológicas, sin ID de dataset ni de interfaz."""

    if batch_size < 1 or tokens < 1:
        raise ValueError("coordinate batch and token counts must be positive")
    if spec.layout is PrimitiveLayout.SEQUENCE:
        position = torch.linspace(0.0, 1.0, tokens, device=like.device, dtype=like.dtype)
        coordinates = torch.stack((position, torch.zeros_like(position)), dim=-1)
    elif spec.layout is PrimitiveLayout.GRID:
        if tokens % 2:
            raise ValueError("GRID coordinates require the canonical even token count")
        columns = tokens // 2
        x = torch.linspace(0.0, 1.0, columns, device=like.device, dtype=like.dtype)
        y = torch.linspace(0.0, 1.0, 2, device=like.device, dtype=like.dtype)
        coordinates = torch.stack(
            (x.repeat(2), y.repeat_interleave(columns)), dim=-1
        )
    else:
        coordinates = like.new_zeros((tokens, 2))
    return coordinates.unsqueeze(0).expand(batch_size, -1, -1)


class GeometryAwarePatternBranch(nn.Module):
    """CNN sólo con topología válida; linear/MLP para lenguaje agregado y control."""

    def __init__(self, spec: InterfaceSpec, tokens: int, dimension: int) -> None:
        super().__init__()
        if spec.source_type is PrimitiveSource.TEMPORAL:
            if spec.length is None:
                raise AssertionError("validated temporal spec lost its length")
            self.encoder: nn.Module = _TemporalPattern(
                spec.channels, spec.length, tokens, dimension
            )
        elif spec.source_type is PrimitiveSource.VISION:
            if spec.height is None or spec.width is None:
                raise AssertionError("validated vision spec lost its geometry")
            self.encoder = _VisionPattern(
                spec.channels, spec.height, spec.width, tokens, dimension
            )
        elif spec.source_type is PrimitiveSource.CONTROL:
            self.encoder = _ControlPattern(spec.input_features, tokens, dimension)
        else:
            self.encoder = _LinearPattern(spec.input_features, tokens, dimension)

    def forward(self, inputs: Tensor) -> Tensor:
        return cast(Tensor, self.encoder(inputs))


@dataclass(frozen=True, slots=True)
class RecyclerAudit:
    attention_entropy: Tensor
    soft_gate_mean: Tensor
    blocked_fraction: Tensor
    iteration_delta_rms: tuple[Tensor, ...]
    continuation_probability: tuple[Tensor, ...]
    residual_rms: Tensor
    algebra_blueprint_hash: str
    algebra_blueprint_json: str


@dataclass(frozen=True, slots=True)
class RecyclerOutput:
    values: Tensor
    delta: Tensor
    residual: Tensor
    audit: RecyclerAudit


class CompatibilityRecycler(nn.Module):
    """Atención recurrente con máscara contractual y gate de plausibilidad.

    Las iteraciones reutilizan exactamente los mismos pesos. Las proyecciones de
    salida y feedback nacen a cero, por lo que la contribución inicial es neutral.
    """

    def __init__(
        self,
        dimension: int = 48,
        heads: int = 4,
        iterations: int = 2,
        algebra_program: AlgebraProgram | None = None,
    ) -> None:
        super().__init__()
        if dimension < 1 or heads < 1 or dimension % heads:
            raise ValueError("dimension must be positive and divisible by heads")
        if iterations not in (1, 2, 4):
            raise ValueError("recycler iterations must be one of 1, 2 or 4")
        self.dimension = dimension
        self.heads = heads
        self.head_dimension = dimension // heads
        self.iterations = iterations
        selected_program = (
            reference_gated_residual_program(dimension)
            if algebra_program is None
            else algebra_program
        )
        _validate_recycler_algebra(selected_program, dimension)
        self.algebra_program = selected_program
        self.algebra: CompiledAlgebraProgram = selected_program.compile()
        self.norm = nn.LayerNorm(dimension)
        self.qkv = nn.Linear(dimension, 3 * dimension)
        self.output = nn.Linear(dimension, dimension)
        self.compatibility_query = nn.Linear(dimension, dimension, bias=False)
        self.compatibility_key = nn.Linear(dimension, dimension, bias=False)
        self.reconstruction = nn.Linear(dimension, dimension)
        self.feedback = nn.Linear(dimension, dimension)
        # Control homeostático mínimo: después de la primera pasada decide
        # cuánto aceptar de cada iteración adicional. Usa sólo estadísticas
        # internas, nunca el ID de interfaz/familia.
        self.continue_controller = nn.Linear(2, 1)
        self.role_embedding = nn.Embedding(len(PrimitiveRole), dimension)
        self.layout_embedding = nn.Embedding(len(PrimitiveLayout), dimension)
        self.source_embedding = nn.Embedding(len(PrimitiveSource), dimension)
        self.coord_projection = nn.Linear(2, dimension, bias=False)
        self.attention_gate = nn.Parameter(torch.tensor(-1.5))
        self.feedback_gate = nn.Parameter(torch.tensor(-2.5))
        # La única frontera neutral del camino atencional es PROJECT dentro de
        # la DSL por defecto. Cero aquí también cortaría ambos gradientes.
        nn.init.zeros_(self.feedback.weight)
        nn.init.zeros_(self.feedback.bias)
        nn.init.eye_(self.reconstruction.weight)
        nn.init.zeros_(self.reconstruction.bias)
        nn.init.zeros_(self.continue_controller.weight)
        nn.init.constant_(self.continue_controller.bias, -1.3862943611198906)

    def forward(self, primitives: PrimitiveBatch) -> RecyclerOutput:
        if primitives.dimension != self.dimension:
            raise ValueError("primitive dimension does not match recycler")
        base = primitives.values
        state = base
        hard_mask = hard_compatibility_mask(primitives)
        blocked = 1.0 - hard_mask.to(dtype=base.dtype).mean()
        iteration_rms: list[Tensor] = []
        continuation_probabilities: list[Tensor] = []
        entropies: list[Tensor] = []
        gate_means: list[Tensor] = []
        for iteration in range(self.iterations):
            enriched = self._enriched(primitives, state)
            normalized = cast(Tensor, self.norm(enriched))
            attention, entropy, gate_mean = self._attention(normalized, hard_mask)
            prediction_error = base - self.reconstruction(state)
            step = (
                torch.sigmoid(self.attention_gate) * self.output(attention)
                + torch.sigmoid(self.feedback_gate) * self.feedback(prediction_error)
            )
            step = step * primitives.valid.unsqueeze(-1).to(dtype=step.dtype)
            previous = state
            candidate = self.algebra({"base": state, "residual": step})["output"]
            if iteration == 0:
                state = candidate
            else:
                valid = primitives.valid.unsqueeze(-1).to(dtype=base.dtype)
                denominator = valid.sum(dim=(1, 2)).clamp_min(1.0) * self.dimension
                error_rms = torch.sqrt(
                    (prediction_error.square() * valid).sum(dim=(1, 2)) / denominator
                    + 1.0e-12
                )
                candidate_delta = candidate - previous
                candidate_rms = torch.sqrt(
                    (candidate_delta.square() * valid).sum(dim=(1, 2)) / denominator
                    + 1.0e-12
                )
                # La política recibe sensores, no una vía que permita a las
                # ramas deformar esos sensores para manipular la decisión.
                controller_features = torch.stack(
                    (error_rms, candidate_rms), dim=-1
                ).detach().to(dtype=self.continue_controller.weight.dtype)
                continuation = torch.sigmoid(
                    self.continue_controller(controller_features)
                ).to(dtype=base.dtype)
                state = previous + continuation.unsqueeze(-1) * candidate_delta
                continuation_probabilities.append(continuation.detach().mean())
            effective_step = state - previous
            iteration_rms.append(_rms(effective_step))
            entropies.append(entropy)
            gate_means.append(gate_mean)
        residual = (base - self.reconstruction(state)) * primitives.valid.unsqueeze(-1).to(
            dtype=base.dtype
        )
        audit = RecyclerAudit(
            attention_entropy=torch.stack(entropies).mean(),
            soft_gate_mean=torch.stack(gate_means).mean(),
            blocked_fraction=blocked,
            iteration_delta_rms=tuple(iteration_rms),
            continuation_probability=tuple(continuation_probabilities),
            residual_rms=_rms(residual),
            algebra_blueprint_hash=self.algebra_blueprint_hash,
            algebra_blueprint_json=self.algebra_blueprint_json,
        )
        return RecyclerOutput(state, state - base, residual, audit)

    @property
    def algebra_blueprint_json(self) -> str:
        return self.algebra_program.to_json()

    @property
    def algebra_blueprint_hash(self) -> str:
        return hashlib.sha256(self.algebra_blueprint_json.encode()).hexdigest()

    def architecture(self) -> dict[str, object]:
        return {
            "dimension": self.dimension,
            "heads": self.heads,
            "iterations": self.iterations,
            "shared_iteration_weights": True,
            "first_iteration_always_active": True,
            "adaptive_bounded_continuation": self.iterations > 1,
            "continuation_features": ["prediction_error_rms", "candidate_step_rms"],
            "continuation_receives_interface_key": False,
            "algebra_blueprint_hash": self.algebra_blueprint_hash,
            "algebra_blueprint_json": self.algebra_blueprint_json,
        }

    def _enriched(self, primitives: PrimitiveBatch, state: Tensor) -> Tensor:
        metadata = (
            self.role_embedding(primitives.role)
            + self.layout_embedding(primitives.layout)
            + self.source_embedding(primitives.source_type)
            + self.coord_projection(primitives.coords.to(dtype=state.dtype))
        )
        confidence = primitives.reliability.to(dtype=state.dtype)
        return cast(Tensor, state + confidence * metadata)

    def _attention(self, values: Tensor, hard_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, tokens, _ = values.shape
        qkv = self.qkv(values).reshape(
            batch, tokens, 3, self.heads, self.head_dimension
        )
        query, key, value = qkv.unbind(dim=2)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        logits = query @ key.transpose(-1, -2) / math.sqrt(self.head_dimension)
        compatibility_query = self.compatibility_query(values)
        compatibility_key = self.compatibility_key(values)
        compatibility_logits = compatibility_query @ compatibility_key.transpose(-1, -2)
        compatibility_logits = compatibility_logits / math.sqrt(self.dimension)
        soft_gate = torch.sigmoid(compatibility_logits)
        logits = logits + torch.log(soft_gate.clamp_min(1e-6)).unsqueeze(1)
        logits = logits.masked_fill(~hard_mask.unsqueeze(1), torch.finfo(logits.dtype).min)
        probabilities = torch.softmax(logits, dim=-1)
        attended = probabilities @ value
        attended = attended.transpose(1, 2).reshape(batch, tokens, self.dimension)
        entropy_terms = -probabilities * torch.log(probabilities.clamp_min(1e-8))
        entropy_per_query = entropy_terms.sum(dim=-1)
        query_valid = hard_mask.any(dim=-1).unsqueeze(1)
        entropy = (entropy_per_query * query_valid).sum()
        entropy = entropy / query_valid.sum().clamp_min(1) / self.heads
        entropy = entropy / math.log(max(2, tokens))
        gate_mean = soft_gate.masked_select(hard_mask).mean()
        return attended, entropy, gate_mean


def hard_compatibility_mask(primitives: PrimitiveBatch) -> Tensor:
    """Contrato: padding/tipos bloqueados y secuencias sin acceso al futuro."""

    role_i = primitives.role.unsqueeze(2)
    role_j = primitives.role.unsqueeze(1)
    memory = int(PrimitiveRole.RESIDUAL_MEMORY)
    memory_pair = (role_i == memory) | (role_j == memory)
    same_layout = primitives.layout.unsqueeze(2) == primitives.layout.unsqueeze(1)
    same_source = primitives.source_type.unsqueeze(2) == primitives.source_type.unsqueeze(1)
    compatible = memory_pair | (same_layout & same_source)
    sequence = int(PrimitiveLayout.SEQUENCE)
    sequence_pair = (
        (primitives.layout.unsqueeze(2) == sequence)
        & (primitives.layout.unsqueeze(1) == sequence)
        & ~memory_pair
    )
    query_position = primitives.coords[..., 0].unsqueeze(2)
    key_position = primitives.coords[..., 0].unsqueeze(1)
    causal = key_position <= query_position + 1.0e-7
    compatible = compatible & (~sequence_pair | causal)
    valid_queries = primitives.valid.unsqueeze(2)
    valid_keys = primitives.valid.unsqueeze(1)
    return compatible & valid_queries & valid_keys


@dataclass(frozen=True, slots=True)
class MemoryWriteAudit:
    attempted: int
    written: int
    skipped: int
    reason: str
    slot_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MemoryRead:
    values: Tensor
    weights: Tensor
    occupied: int


class ResidualPrototypeMemory(nn.Module):
    """K prototipos EMA; lectura pura y escritura explícita, acotada y auditable."""

    def __init__(self, capacity: int = 8, dimension: int = 48, ema_rate: float = 0.1) -> None:
        super().__init__()
        if capacity < 1 or dimension < 1:
            raise ValueError("memory capacity and dimension must be positive")
        if not 0.0 < ema_rate <= 1.0:
            raise ValueError("ema_rate must be in (0, 1]")
        self.capacity = capacity
        self.dimension = dimension
        self.ema_rate = float(ema_rate)
        self.write_enabled = False
        self.slots: Tensor
        self.counts: Tensor
        self.ages: Tensor
        self.utilities: Tensor
        self.register_buffer("slots", torch.zeros(capacity, dimension))
        self.register_buffer("counts", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("ages", torch.zeros(capacity, dtype=torch.long))
        self.register_buffer("utilities", torch.zeros(capacity))

    @property
    def occupied(self) -> int:
        return int((self.counts > 0).sum().item())

    def read(self, query: Tensor) -> MemoryRead:
        if query.ndim != 2 or query.shape[-1] != self.dimension:
            raise ValueError("memory query must be [batch, dimension]")
        if not query.is_floating_point() or not bool(torch.isfinite(query).all()):
            raise ValueError("memory query must be finite and floating")
        occupied = self.counts > 0
        if not bool(occupied.any()):
            return MemoryRead(
                torch.zeros_like(query),
                query.new_zeros((query.shape[0], self.capacity)),
                0,
            )
        normalized_query = torch.nn.functional.normalize(query, dim=-1)
        normalized_slots = torch.nn.functional.normalize(
            self.slots.to(dtype=query.dtype), dim=-1
        )
        logits = normalized_query @ normalized_slots.transpose(0, 1)
        logits = logits.masked_fill(~occupied.unsqueeze(0), torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        values = weights @ self.slots.to(dtype=query.dtype)
        return MemoryRead(values, weights, self.occupied)

    def write(
        self,
        residuals: Tensor,
        *,
        enabled: bool | None = None,
        eligibility: Tensor | None = None,
    ) -> MemoryWriteAudit:
        if residuals.ndim != 2 or residuals.shape[-1] != self.dimension:
            raise ValueError("memory residuals must be [batch, dimension]")
        if not residuals.is_floating_point() or not bool(torch.isfinite(residuals).all()):
            raise ValueError("memory residuals must be finite and floating")
        requested = self.write_enabled if enabled is None else enabled
        if not requested:
            return MemoryWriteAudit(residuals.shape[0], 0, residuals.shape[0], "DISABLED", ())
        if not self.training:
            return MemoryWriteAudit(
                residuals.shape[0], 0, residuals.shape[0], "EVAL_FORBIDDEN", ()
            )
        if eligibility is None:
            eligible = torch.ones(residuals.shape[0], dtype=torch.bool, device=residuals.device)
        else:
            if eligibility.shape != (residuals.shape[0],):
                raise ValueError("eligibility must have shape [batch]")
            if eligibility.is_floating_point() and (
                not bool(torch.isfinite(eligibility).all())
                or bool(((eligibility < 0.0) | (eligibility > 1.0)).any())
            ):
                raise ValueError("floating eligibility must be finite and in [0, 1]")
            eligible = eligibility.to(device=residuals.device, dtype=torch.bool)
        eligible = eligible & (residuals.norm(dim=-1) > 1e-8)
        candidates = residuals[eligible].detach().to(device=self.slots.device, dtype=self.slots.dtype)
        if candidates.numel() == 0:
            return MemoryWriteAudit(
                residuals.shape[0], 0, residuals.shape[0], "NO_ELIGIBLE_RESIDUAL", ()
            )
        selected: list[int] = []
        with torch.no_grad():
            self.ages.add_(1)
            for candidate in candidates:
                empty = torch.nonzero(self.counts == 0, as_tuple=False).flatten()
                if len(empty):
                    index = int(empty[0].item())
                    updated = candidate
                else:
                    similarities = torch.nn.functional.cosine_similarity(
                        self.slots, candidate.unsqueeze(0), dim=-1
                    )
                    index = int(similarities.argmax().item())
                    updated = (1.0 - self.ema_rate) * self.slots[index] + (
                        self.ema_rate * candidate
                    )
                norm = updated.norm().clamp_min(1e-8)
                self.slots[index].copy_(updated / norm)
                self.counts[index].add_(1)
                self.ages[index].zero_()
                selected.append(index)
        written = len(selected)
        return MemoryWriteAudit(
            residuals.shape[0],
            written,
            residuals.shape[0] - written,
            "WRITTEN",
            tuple(selected),
        )

    def as_primitives(self, batch_size: int, like: Tensor) -> PrimitiveBatch | None:
        occupied = self.counts > 0
        if not bool(occupied.any()):
            return None
        values = self.slots.to(device=like.device, dtype=like.dtype).unsqueeze(0)
        values = values.expand(batch_size, -1, -1)
        valid = occupied.to(device=like.device).unsqueeze(0).expand(batch_size, -1)
        reliability = valid.unsqueeze(-1).to(dtype=like.dtype)
        return primitive_batch(
            values,
            role=PrimitiveRole.RESIDUAL_MEMORY,
            layout=PrimitiveLayout.SET,
            source_type=PrimitiveSource.MEMORY,
            valid=valid,
            reliability=reliability,
        )


@dataclass(frozen=True, slots=True)
class ModelAudit:
    phenotype_rms: Tensor
    pattern_rms: Tensor
    recycle_rms: Tensor
    residual_rms: Tensor
    memory_read_rms: Tensor
    pattern_gate: Tensor
    recycle_gate: Tensor
    residual_gate: Tensor
    recycler: RecyclerAudit
    memory_write: MemoryWriteAudit


@dataclass(frozen=True, slots=True)
class OrganismOutput:
    logits: Tensor
    pre_recycler_logits: Tensor
    pattern_logits: Tensor
    recycler_logits: Tensor
    hidden: Tensor
    phenotype: Tensor
    patterns: Tensor
    recycle_delta: Tensor
    residual: Tensor
    audit: ModelAudit


class ThreeBranchPrimitiveOrganism(nn.Module):
    """Fenotipo rápido + patrones modales + recycler, con heads separados."""

    def __init__(
        self,
        interfaces: list[InterfaceSpec],
        *,
        dimension: int = 48,
        tokens: int = 8,
        heads: int = 4,
        recycle_iterations: int = 2,
        memory_capacity: int = 8,
        algebra_program: AlgebraProgram | None = None,
        external_pattern_interfaces: set[str] | None = None,
    ) -> None:
        super().__init__()
        if not interfaces or len({item.key for item in interfaces}) != len(interfaces):
            raise ValueError("interfaces must be non-empty and uniquely keyed")
        if dimension < 1 or tokens < 1:
            raise ValueError("dimension and tokens must be positive")
        self.dimension = dimension
        self.tokens = tokens
        self.interface_specs = {item.key: item for item in interfaces}
        external = set() if external_pattern_interfaces is None else set(
            external_pattern_interfaces
        )
        if not external <= set(self.interface_specs):
            raise ValueError("external_pattern_interfaces contains an unknown interface")
        self.external_pattern_interfaces = external
        self.adapters = nn.ModuleDict(
            {
                spec.key: FastPhenotypeBranch(spec.input_features, tokens, dimension)
                for spec in interfaces
            }
        )
        self.pattern_branches = nn.ModuleDict(
            {
                spec.key: GeometryAwarePatternBranch(spec, tokens, dimension)
                for spec in interfaces
                if spec.key not in external
            }
        )
        self.heads = nn.ModuleDict(
            {spec.key: nn.Linear(dimension, spec.outputs) for spec in interfaces}
        )
        # Cabezas auxiliares siempre frescas: enseñan C+A sin convertirlas en herencia.
        self.pattern_heads = nn.ModuleDict(
            {
                spec.key: nn.Linear(tokens * dimension, spec.outputs)
                for spec in interfaces
            }
        )
        self.recycler_heads = nn.ModuleDict(
            {
                spec.key: nn.Linear(
                    2 * tokens * dimension, spec.outputs, bias=False
                )
                for spec in interfaces
            }
        )
        self.recycler = CompatibilityRecycler(
            dimension, heads, recycle_iterations, algebra_program
        )
        self.residual_memory = ResidualPrototypeMemory(memory_capacity, dimension)
        self.residual_projection = nn.Linear(dimension, dimension)
        nn.init.zeros_(self.residual_projection.weight)
        nn.init.zeros_(self.residual_projection.bias)
        # Cabezas C nacen con logits cero; un gate fresco por interfaz puede
        # mezclar logits compatibles sin exigir que P y C compartan base latente.
        self.pattern_fusion_gates = nn.ParameterDict(
            {spec.key: nn.Parameter(torch.tensor(1.0)) for spec in interfaces}
        )
        self.recycler_fusion_gates = nn.ParameterDict(
            {spec.key: nn.Parameter(torch.tensor(-1.0)) for spec in interfaces}
        )
        self.residual_gate = nn.Parameter(torch.tensor(-2.0))
        for head in self.heads.values():
            linear = cast(nn.Linear, head)
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)
        for head in self.pattern_heads.values():
            # Peso no nulo evita el deadlock cabeza=0 + rama C=0; el bias nulo
            # conserva logits auxiliares neutros al nacer.
            linear = cast(nn.Linear, head)
            nn.init.zeros_(linear.bias)
        for head in self.recycler_heads.values():
            linear = cast(nn.Linear, head)
            if linear.bias is not None:
                raise AssertionError("recycler correction heads must remain bias-free")

    def forward(
        self,
        interface: str,
        inputs: Tensor,
        *,
        allow_memory_write: bool = False,
        memory_eligibility: Tensor | None = None,
        pattern_override: Tensor | None = None,
    ) -> OrganismOutput:
        spec = self.interface_specs.get(interface)
        if spec is None:
            raise KeyError(f"unknown interface {interface}")
        if inputs.ndim != 2 or inputs.shape[-1] != spec.input_features:
            raise ValueError("inputs do not match the selected interface")
        if not inputs.is_floating_point() or not bool(torch.isfinite(inputs).all()):
            raise ValueError("inputs must be finite and floating")

        phenotype = cast(Tensor, self.adapters[interface](inputs))
        if pattern_override is not None:
            expected = (inputs.shape[0], self.tokens, self.dimension)
            if tuple(pattern_override.shape) != expected:
                raise ValueError(f"pattern_override must have shape {expected}")
            if (
                not pattern_override.is_floating_point()
                or not bool(torch.isfinite(pattern_override).all())
            ):
                raise ValueError("pattern_override must be finite and floating")
            patterns = pattern_override
        elif interface in self.pattern_branches:
            patterns = cast(Tensor, self.pattern_branches[interface](inputs))
        else:
            raise ValueError("external pattern interface requires pattern_override")
        coordinates = token_coordinates(
            spec,
            batch_size=inputs.shape[0],
            tokens=self.tokens,
            like=phenotype,
        )
        phenotype_primitives = primitive_batch(
            phenotype,
            role=PrimitiveRole.PHENOTYPE,
            layout=spec.layout,
            source_type=spec.source_type,
            coords=coordinates,
        )
        pattern_primitives = primitive_batch(
            patterns,
            role=PrimitiveRole.PATTERN,
            layout=spec.layout,
            source_type=spec.source_type,
            coords=coordinates,
        )
        # A observa las primitivas, pero su objetivo correctivo no puede
        # reescribir encubiertamente P/C a través del banco.
        batches = [
            phenotype_primitives.with_values(phenotype.detach()),
            pattern_primitives.with_values(patterns.detach()),
        ]
        memory_primitives = self.residual_memory.as_primitives(inputs.shape[0], phenotype)
        if memory_primitives is not None:
            batches.append(memory_primitives)
        bank = PrimitiveBatch.concatenate(batches)
        recycled = self.recycler(bank)
        phenotype_summary = phenotype_primitives.masked_mean()
        pattern_summary = pattern_primitives.masked_mean()
        recycle_summary = bank.masked_mean(recycled.delta)
        residual_summary = bank.masked_mean(recycled.residual)
        memory_read = self.residual_memory.read(residual_summary)
        residual_contribution = self.residual_projection(residual_summary)
        residual_hidden = torch.sigmoid(self.residual_gate) * (
            residual_contribution + memory_read.values
        )
        hidden = phenotype_summary + residual_hidden
        main_head = cast(nn.Linear, self.heads[interface])
        # La base P+C es causalmente independiente de A y de la memoria.
        phenotype_logits = cast(Tensor, main_head(phenotype_summary))
        pattern_logits = cast(
            Tensor,
            self.pattern_heads[interface](patterns.flatten(start_dim=1)),
        )
        attention_correction = cast(
            Tensor,
            self.recycler_heads[interface](
                recycled.delta[:, : 2 * self.tokens].flatten(start_dim=1)
            ),
        )
        memory_correction = torch.nn.functional.linear(
            residual_hidden,
            main_head.weight.detach(),
            bias=None,
        )
        recycler_logits = attention_correction + memory_correction
        pattern_fusion_gate = torch.sigmoid(self.pattern_fusion_gates[interface])
        pattern_mixed = (
            (1.0 - pattern_fusion_gate) * phenotype_logits
            + pattern_fusion_gate * pattern_logits
        )
        recycler_fusion_gate = torch.sigmoid(
            self.recycler_fusion_gates[interface]
        )
        # A no reemplaza una predicción P+C ya competente: aprende una
        # corrección residual exactamente nula al nacer.
        logits = pattern_mixed + recycler_fusion_gate * recycler_logits
        memory_write = self.residual_memory.write(
            residual_summary,
            enabled=allow_memory_write,
            eligibility=memory_eligibility,
        )
        audit = ModelAudit(
            phenotype_rms=_rms(phenotype_summary),
            pattern_rms=_rms(pattern_summary),
            recycle_rms=_rms(recycle_summary),
            residual_rms=_rms(residual_summary),
            memory_read_rms=_rms(memory_read.values),
            pattern_gate=pattern_fusion_gate,
            recycle_gate=recycler_fusion_gate,
            residual_gate=torch.sigmoid(self.residual_gate),
            recycler=recycled.audit,
            memory_write=memory_write,
        )
        return OrganismOutput(
            logits,
            pattern_mixed,
            pattern_logits,
            recycler_logits,
            hidden,
            phenotype,
            patterns,
            recycled.delta,
            recycled.residual,
            audit,
        )

    def parameter_groups(self) -> dict[str, list[nn.Parameter]]:
        """Separa fenotipo/head, patrones, recycler y memoria/gates para LR distintos."""

        phenotype = [
            *self.adapters.parameters(),
            *self.heads.parameters(),
            *self.pattern_heads.parameters(),
        ]
        patterns = list(self.pattern_branches.parameters())
        recycler = [
            *self.recycler.parameters(),
            *self.recycler_heads.parameters(),
            *self.residual_projection.parameters(),
        ]
        gates = [
            *self.pattern_fusion_gates.parameters(),
            *self.recycler_fusion_gates.parameters(),
            self.residual_gate,
        ]
        return {
            "phenotype": phenotype,
            "patterns": patterns,
            "recycler": recycler,
            "homeostatic_gates": gates,
        }

    def architecture(self) -> dict[str, object]:
        return {
            "dimension": self.dimension,
            "tokens_per_branch": self.tokens,
            "interfaces": {
                key: {
                    "input_features": spec.input_features,
                    "outputs": spec.outputs,
                    "source_type": spec.source_type.name,
                    "layout": spec.layout.name,
                }
                for key, spec in sorted(self.interface_specs.items())
            },
            "attention_receives_interface_key": False,
            "token_coordinates": "NORMALIZED_SEQUENCE_OR_CANONICAL_2x4_GRID",
            "hard_temporal_mask": "CAUSAL_NO_FUTURE_KEYS",
            "dual_pattern_auxiliary_heads": True,
            "auxiliary_heads_are_fresh_nonheritable": True,
            "pattern_fusion": "PER_INTERFACE_CONVEX_LOGIT_GATE",
            "pattern_readout": "POSITION_PRESERVING_FLAT_8xD_FRESH_HEAD",
            "recycler_fusion": "PER_INTERFACE_GATED_RESIDUAL_LOGIT_CORRECTION",
            "recycler_readout": (
                "POSITION_PRESERVING_FLAT_DELTA_16xD_FRESH_CORRECTION_HEAD"
            ),
            "recycler_auxiliary_target": "DETACHED_PRE_RECYCLER_PLUS_UNIT_CORRECTION",
            "recycler_correction_head_bias": False,
            "recycler_bank_branch_values_detached": True,
            "pre_recycler_excludes_recycler_and_memory": True,
            "external_pattern_interfaces": sorted(self.external_pattern_interfaces),
            "residual_memory_capacity": self.residual_memory.capacity,
            "recycler": self.recycler.architecture(),
        }


def _rms(values: Tensor) -> Tensor:
    return values.float().square().mean().sqrt()


def _validate_recycler_algebra(program: AlgebraProgram, dimension: int) -> None:
    required = {"base", "residual"}
    if set(program.inputs) != required or program.outputs != ("output",):
        raise ValueError("recycler algebra requires base/residual inputs and output")
    signatures = program.signatures
    for name in (*sorted(required), "output"):
        signature = signatures[name]
        if signature.rank != 3 or signature.dimension != dimension:
            raise ValueError("recycler algebra signatures must be [batch, tokens, dimension]")

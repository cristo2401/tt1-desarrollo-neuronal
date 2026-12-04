"""Controles MLP estaticos, fijos y performance-blind para PrimitiveArena."""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from neurodev_phase5sol.arena import ArenaSplit, PrimitiveArena, PrimitiveArenaDataset
from neurodev_phase5sol.baselines import (
    ARENA_INPUT_KEYS,
    ArenaInputSpec,
    StaticArenaBaseline,
)
from neurodev_phase5sol.checkpoint import model_state_sha256
from neurodev_phase5sol.io import write_hashed_torch_bundle, write_json_atomic
from neurodev_phase5sol.provenance import runtime_provenance

STATIC_SCHEMA: Final = "phase5-sol-static-arena-pilot-v1"
STATIC_CHECKPOINT_SCHEMA: Final = "phase5-sol-static-arena-pilot-checkpoint-v1"
SOL_REFERENCE_PARAMETERS: Final = 73_789
SOL_REFERENCE_BATCH_SIZE: Final = 64
SOL_REFERENCE_FORWARD_MACS: Final = 59_822_208
SOL_REFERENCE_TRAINING_MACS: Final = 179_466_624


class StaticPilotCondition(StrEnum):
    STATIC_PARAM_MATCHED = "STATIC_PARAM_MATCHED"
    STATIC_COMPUTE_MATCHED = "STATIC_COMPUTE_MATCHED"


@dataclass(frozen=True, slots=True)
class StaticControlDefinition:
    condition: StaticPilotCondition
    depth: int
    width: int
    expected_parameters: int

    def to_dict(self) -> dict[str, object]:
        return {
            "condition": self.condition.value,
            "family": "STATIC_ARENA_MLP",
            "depth": self.depth,
            "width": self.width,
            "expected_parameters": self.expected_parameters,
            "selection_uses_performance": False,
            "selection_status": "FIXED_PROVISIONAL_PERFORMANCE_BLIND",
        }


STATIC_CONTROLS: Final = {
    StaticPilotCondition.STATIC_PARAM_MATCHED: StaticControlDefinition(
        StaticPilotCondition.STATIC_PARAM_MATCHED,
        depth=4,
        width=120,
        expected_parameters=73_682,
    ),
    StaticPilotCondition.STATIC_COMPUTE_MATCHED: StaticControlDefinition(
        StaticPilotCondition.STATIC_COMPUTE_MATCHED,
        depth=4,
        width=512,
        expected_parameters=916_482,
    ),
}


@dataclass(frozen=True, slots=True)
class StaticArenaPilotConfig:
    steps: int = 240
    batch_size: int = 64
    learning_rate: float = 7.0e-4
    weight_decay: float = 8.0e-5
    gradient_clip: float = 3.0
    evaluation_batch_size: int = 256
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.steps < 1 or self.batch_size < 1 or self.evaluation_batch_size < 1:
            raise ValueError("static pilot step and batch counts must be positive")
        values = (self.learning_rate, self.gradient_clip)
        if any(value <= 0.0 or not math.isfinite(value) for value in values):
            raise ValueError("static pilot learning rate and clip must be finite and positive")
        if self.weight_decay < 0.0 or not math.isfinite(self.weight_decay):
            raise ValueError("static pilot weight decay must be finite and non-negative")

    @property
    def checkpoints(self) -> tuple[int, ...]:
        return tuple(sorted({0, self.steps // 4, self.steps // 2, self.steps}))

    @property
    def is_canonical(self) -> bool:
        return self == StaticArenaPilotConfig()


def build_static_arena_model(
    arena: PrimitiveArena,
    condition: StaticPilotCondition,
    *,
    seed: int,
    device: torch.device,
) -> tuple[StaticArenaBaseline, ArenaInputSpec]:
    """Construye uno de los dos controles cerrados sin consultar rendimiento."""

    _seed_everything(seed, deterministic=True)
    dataset = arena.dataset(ArenaSplit.TRAIN_DISCOVERY)
    spec = ArenaInputSpec.from_sample(dataset[0])
    definition = STATIC_CONTROLS[condition]
    model = StaticArenaBaseline(
        spec,
        width=definition.width,
        depth=definition.depth,
    ).to(device)
    allocated = sum(parameter.numel() for parameter in model.parameters())
    if allocated != definition.expected_parameters:
        raise RuntimeError(
            f"fixed {condition.value} parameter count changed: "
            f"expected {definition.expected_parameters}, found {allocated}"
        )
    if model.analytic_parameter_count != allocated:
        raise RuntimeError("static analytic and allocated parameter counts disagree")
    return model, spec


def run_static_arena_pilot(
    *,
    seed: int,
    condition: StaticPilotCondition,
    output_path: Path,
    device: torch.device,
    config: StaticArenaPilotConfig | None = None,
) -> dict[str, Any]:
    """Entrena un control fijo solo sobre discovery y escribe artefactos auditables."""

    resolved = StaticArenaPilotConfig() if config is None else config
    _seed_everything(seed, deterministic=resolved.deterministic)
    arena = PrimitiveArena()
    model, spec = build_static_arena_model(
        arena,
        condition,
        seed=seed,
        device=device,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=resolved.learning_rate,
        weight_decay=resolved.weight_decay,
    )
    train_data = arena.dataset(ArenaSplit.TRAIN_DISCOVERY)
    loader_generator = torch.Generator().manual_seed(seed + 101)
    loader = DataLoader(
        train_data,
        batch_size=resolved.batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
        drop_last=False,
    )
    iterator = cast(Iterator[dict[str, Tensor]], iter(loader))
    curves: dict[str, list[dict[str, float]]] = {
        split.value: [] for split in ArenaSplit
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    _record_scores(model, arena, device, resolved, 0, curves)
    last_training_audit: dict[str, float] = {}
    for step in range(1, resolved.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = cast(Iterator[dict[str, Tensor]], iter(loader))
            batch = next(iterator)
        model.train()
        inputs = _device_inputs(batch, device)
        targets = batch["target"].to(device=device, dtype=torch.long)
        logits = model(inputs)
        loss = torch.nn.functional.cross_entropy(logits.float(), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), resolved.gradient_clip
        )
        optimizer.step()
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError("static pilot produced a non-finite loss")
        last_training_audit = {
            "loss": float(loss.detach().cpu()),
            "gradient_norm": float(gradient_norm.detach().cpu()),
        }
        if step in resolved.checkpoints:
            _record_scores(model, arena, device, resolved, step, curves)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - started
    peak_vram = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    state_before = model_state_sha256(model)
    _record_scores(
        model,
        arena,
        device,
        resolved,
        resolved.steps,
        curves,
        append=False,
    )
    state_after = model_state_sha256(model)
    if state_before != state_after:
        raise RuntimeError("frozen static pilot evaluation changed model state")
    profile = static_symbolic_profile(model, resolved.batch_size)
    result: dict[str, Any] = {
        "schema": STATIC_SCHEMA,
        "status": "RETROSPECTIVE_CONTAMINATED_DISCOVERY",
        "scientific_claims_allowed": False,
        "causal_claims_allowed": False,
        "confirmatory_claims_allowed": False,
        "seed": seed,
        "condition": condition.value,
        "config": asdict(resolved),
        "canonical_protocol": {
            "steps": 240,
            "batch_size": 64,
            "checkpoints": [0, 60, 120, 240],
            "optimizer": "AdamW",
            "learning_rate": 7.0e-4,
            "weight_decay": 8.0e-5,
            "gradient_clip": 3.0,
            "this_run_matches_canonical_protocol": resolved.is_canonical,
        },
        "selection": {
            **STATIC_CONTROLS[condition].to_dict(),
            "selected_before_scores": True,
            "targets_or_scores_inspected_for_selection": False,
        },
        "training_objective": {
            "main_cross_entropy_weight": 1.0,
            "auxiliary_losses": [],
        },
        "arena_audit": arena.audit().to_dict(),
        "interface": spec.to_dict(),
        "curves": curves,
        "auc": {
            split: _curve_auc(rows, resolved.steps) for split, rows in curves.items()
        },
        "last_training_audit": last_training_audit,
        "architecture": model.architecture(),
        "parameters": {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            ),
        },
        "symbolic_resource_profile": profile,
        "resources": {
            "device": str(device),
            "wall_seconds": wall_seconds,
            "peak_vram_bytes": peak_vram,
        },
        "runtime": runtime_provenance(device=device),
        "integrity": {
            "model_hash_before_frozen_eval": state_before,
            "model_hash_after_frozen_eval": state_after,
            "frozen_eval_unchanged": state_before == state_after,
            "legacy_data_loaded": False,
            "legacy_validation_or_test_loaded": False,
            "new_external_data_loaded": False,
            "confirmatory_arena_created": False,
            "memory_writes": 0,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_path, result)
    write_hashed_torch_bundle(
        output_path.with_suffix(".pt"),
        {
            "schema": STATIC_CHECKPOINT_SCHEMA,
            "seed": seed,
            "condition": condition.value,
            "config": asdict(resolved),
            "model_state_dict": model.state_dict(),
            "architecture": model.architecture(),
            "symbolic_resource_profile": profile,
            "arena_spec_hash": arena.arena_spec_hash,
            "model_state_sha256": state_after,
        },
    )
    return _json_roundtrip(result)


def static_symbolic_profile(
    model: StaticArenaBaseline, batch_size: int
) -> dict[str, object]:
    """Perfil cerrado de Linear MACs; activaciones y movimiento quedan excluidos."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    parameters = model.analytic_parameter_count
    forward = model.analytic_forward_macs(batch_size)
    training = 3 * forward
    reference_forward = SOL_REFERENCE_FORWARD_MACS * batch_size // SOL_REFERENCE_BATCH_SIZE
    reference_training = SOL_REFERENCE_TRAINING_MACS * batch_size // SOL_REFERENCE_BATCH_SIZE
    return {
        "method": "SYMBOLIC_STATIC_MLP_V1",
        "batch_size": batch_size,
        "allocated_parameters": parameters,
        "trainable_parameters": parameters,
        "forward_macs_per_step": forward,
        "differentiable_forward_macs_per_step": forward,
        "training_macs_per_step": training,
        "training_step_convention": "forward + 2 * differentiable_forward",
        "excluded_from_macs": [
            "activations",
            "normalization",
            "masking",
            "concatenation",
            "tensor movement",
        ],
        "sol_reference": {
            "revision": "CAUSALLY_ISOLATED_CONSERVATIVE_CORRECTION_V12",
            "batch_size": batch_size,
            "allocated_parameters": SOL_REFERENCE_PARAMETERS,
            "forward_macs_per_step": reference_forward,
            "training_macs_per_step": reference_training,
        },
        "parameter_mismatch_fraction": abs(parameters - SOL_REFERENCE_PARAMETERS)
        / SOL_REFERENCE_PARAMETERS,
        "training_mac_mismatch_fraction": abs(training - reference_training)
        / reference_training,
        "selection_uses_performance": False,
    }


def summarize_static_arena_pilots(
    root: Path, output_path: Path | None = None
) -> dict[str, Any]:
    """Resumen pareado descriptivo de los dos controles estaticos por seed."""

    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        if path.name.endswith(".sha256.json"):
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("schema") == STATIC_SCHEMA:
            row = {str(key): value for key, value in raw.items()}
            _validate_summary_row(row, path)
            rows.append(row)
    if not rows:
        raise ValueError("no static arena pilot results found")
    observed: dict[tuple[int, str], Path] = {}
    by_condition: dict[str, list[dict[str, Any]]] = {
        condition.value: [] for condition in StaticPilotCondition
    }
    for row in rows:
        seed = _integer(row.get("seed"), "seed")
        condition = _condition_string(row.get("condition"))
        key = (seed, condition)
        if key in observed:
            raise ValueError(f"duplicate static seed/condition {key}")
        observed[key] = root
        by_condition[condition].append(row)
    seed_sets = {
        condition: {_integer(row["seed"], "seed") for row in selected}
        for condition, selected in by_condition.items()
    }
    if any(not seeds for seeds in seed_sets.values()):
        raise ValueError("both static pilot conditions are required")
    if len({frozenset(seeds) for seeds in seed_sets.values()}) != 1:
        raise ValueError("static conditions must use exactly the same seeds")
    conditions = {
        condition: _condition_summary(selected)
        for condition, selected in by_condition.items()
    }
    param = by_condition[StaticPilotCondition.STATIC_PARAM_MATCHED.value]
    compute = by_condition[StaticPilotCondition.STATIC_COMPUTE_MATCHED.value]
    paired = {
        "direction": "STATIC_PARAM_MATCHED - STATIC_COMPUTE_MATCHED",
        "endpoint": {
            split.value: _paired_static_delta(param, compute, split.value, "endpoint")
            for split in ArenaSplit
        },
        "auc": {
            split.value: _paired_static_delta(param, compute, split.value, "auc")
            for split in ArenaSplit
        },
    }
    summary: dict[str, Any] = {
        "schema": "phase5-sol-static-arena-pilot-summary-v1",
        "status": "RETROSPECTIVE_CONTAMINATED_DISCOVERY_SUMMARY",
        "scientific_claims_allowed": False,
        "causal_claims_allowed": False,
        "confirmatory_claims_allowed": False,
        "runs": len(rows),
        "conditions": conditions,
        "paired_comparison": paired,
    }
    primitive = _json_roundtrip(summary)
    if output_path is not None:
        write_json_atomic(output_path, primitive)
    return primitive


def _condition_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: _integer(row["seed"], "seed"))
    return {
        "runs": len(ordered),
        "seeds": [_integer(row["seed"], "seed") for row in ordered],
        "endpoint": {
            split.value: _descriptive(
                [_static_value(row, split.value, "endpoint") for row in ordered]
            )
            for split in ArenaSplit
        },
        "auc": {
            split.value: _descriptive(
                [_static_value(row, split.value, "auc") for row in ordered]
            )
            for split in ArenaSplit
        },
    }


def _paired_static_delta(
    first: Sequence[dict[str, Any]],
    second: Sequence[dict[str, Any]],
    split: str,
    metric: str,
) -> dict[str, Any]:
    left = {_integer(row["seed"], "seed"): row for row in first}
    right = {_integer(row["seed"], "seed"): row for row in second}
    paired = [
        {
            "seed": seed,
            "param_matched": _static_value(left[seed], split, metric),
            "compute_matched": _static_value(right[seed], split, metric),
            "delta": _static_value(left[seed], split, metric)
            - _static_value(right[seed], split, metric),
        }
        for seed in sorted(set(left) & set(right))
    ]
    return {
        "power_status": (
            "PILOT_UNDERPOWERED" if len(paired) < 6 else "PILOT_DESCRIPTIVE"
        ),
        "paired_deltas": paired,
        **_descriptive([float(row["delta"]) for row in paired]),
    }


def _static_value(row: Mapping[str, Any], split: str, metric: str) -> float:
    if metric == "auc":
        auc = _mapping(row.get("auc"), "auc")
        return _finite_number(auc.get(split), f"auc.{split}")
    curves = _mapping(row.get("curves"), "curves")
    raw_rows = curves.get(split)
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError(f"curve {split} must be a non-empty array")
    endpoint = _mapping(raw_rows[-1], f"curves.{split}[-1]")
    return _finite_number(endpoint.get("score"), f"endpoint.{split}")


def _descriptive(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("descriptive summary requires at least one value")
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "minimum": min(values),
        "maximum": max(values),
        "positive_fraction": sum(value > 0.0 for value in values) / len(values),
    }


def _validate_summary_row(row: Mapping[str, Any], path: Path) -> None:
    _integer(row.get("seed"), "seed")
    _condition_string(row.get("condition"))
    if row.get("status") != "RETROSPECTIVE_CONTAMINATED_DISCOVERY":
        raise ValueError(f"invalid static status in {path}")
    if row.get("scientific_claims_allowed") is not False:
        raise ValueError(f"scientific claims flag is invalid in {path}")
    selection = _mapping(row.get("selection"), "selection")
    if selection.get("targets_or_scores_inspected_for_selection") is not False:
        raise ValueError(f"static selection is not performance-blind in {path}")
    integrity = _mapping(row.get("integrity"), "integrity")
    before = integrity.get("model_hash_before_frozen_eval")
    after = integrity.get("model_hash_after_frozen_eval")
    if (
        integrity.get("frozen_eval_unchanged") is not True
        or not isinstance(before, str)
        or len(before) != 64
        or before != after
    ):
        raise ValueError(f"static frozen evaluation integrity failed in {path}")
    for split in ArenaSplit:
        _static_value(row, split.value, "endpoint")
        _static_value(row, split.value, "auc")


def _record_scores(
    model: StaticArenaBaseline,
    arena: PrimitiveArena,
    device: torch.device,
    config: StaticArenaPilotConfig,
    step: int,
    curves: dict[str, list[dict[str, float]]],
    *,
    append: bool = True,
) -> None:
    for split in ArenaSplit:
        score = _accuracy(
            model,
            arena.dataset(split),
            device,
            config.evaluation_batch_size,
        )
        row = {"step": float(step), "score": score}
        if append:
            curves[split.value].append(row)
        elif curves[split.value] and curves[split.value][-1]["step"] == float(step):
            curves[split.value][-1] = row


def _accuracy(
    model: StaticArenaBaseline,
    dataset: PrimitiveArenaDataset,
    device: torch.device,
    batch_size: int,
) -> float:
    model.eval()
    correct = 0
    total = 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for raw_batch in loader:
            batch = cast(dict[str, Tensor], raw_batch)
            targets = batch["target"].to(device=device, dtype=torch.long)
            logits = model(_device_inputs(batch, device))
            correct += int((logits.argmax(dim=-1) == targets).sum().item())
            total += int(targets.shape[0])
    return correct / max(1, total)


def _device_inputs(batch: Mapping[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {name: batch[name].to(device=device) for name in ARENA_INPUT_KEYS}


def _curve_auc(rows: list[dict[str, float]], maximum_step: int) -> float:
    x = np.asarray([row["step"] / maximum_step for row in rows], dtype=np.float64)
    y = np.asarray([row["score"] for row in rows], dtype=np.float64)
    return float(np.trapezoid(y, x))


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    return {str(key): item for key, item in value.items()}


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    return int(value)


def _condition_string(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("condition must be a string")
    try:
        return StaticPilotCondition(value).value
    except ValueError as error:
        raise ValueError(f"unknown static condition: {value}") from error


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _json_roundtrip(payload: Mapping[str, Any]) -> dict[str, Any]:
    decoded = json.loads(json.dumps(payload, sort_keys=True, allow_nan=False))
    if not isinstance(decoded, dict):
        raise TypeError("static pilot JSON root must remain an object")
    return cast(dict[str, Any], decoded)


def _seed_everything(seed: int, *, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(deterministic)


__all__ = [
    "STATIC_CONTROLS",
    "StaticArenaPilotConfig",
    "StaticPilotCondition",
    "build_static_arena_model",
    "run_static_arena_pilot",
    "static_symbolic_profile",
    "summarize_static_arena_pilots",
]

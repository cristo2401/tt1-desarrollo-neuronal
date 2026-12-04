"""Piloto técnico de PrimitiveArena; sus resultados no son confirmatorios."""

from __future__ import annotations

import json
import math
import random
import statistics
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from neurodev_phase5sol.arena import ArenaSplit, PrimitiveArena, PrimitiveArenaDataset
from neurodev_phase5sol.checkpoint import model_state_sha256
from neurodev_phase5sol.io import write_hashed_torch_bundle, write_json_atomic
from neurodev_phase5sol.model import (
    InterfaceSpec,
    OrganismOutput,
    ThreeBranchPrimitiveOrganism,
)
from neurodev_phase5sol.primitives import PrimitiveLayout, PrimitiveSource
from neurodev_phase5sol.provenance import runtime_provenance


class PilotCondition(StrEnum):
    SOL_FULL_T2 = "SOL_FULL_T2"
    SOL_T1 = "SOL_T1"
    SOL_NO_PATTERN_SHAM = "SOL_NO_PATTERN_SHAM"


@dataclass(frozen=True, slots=True)
class ArenaPilotConfig:
    steps: int = 240
    batch_size: int = 64
    phenotype_learning_rate: float = 7.0e-4
    pattern_learning_rate: float = 7.0e-4
    recycler_learning_rate: float = 1.5e-4
    gate_learning_rate: float = 2.0e-4
    weight_decay: float = 8.0e-5
    gradient_clip: float = 3.0
    evaluation_batch_size: int = 256
    pattern_auxiliary_weight: float = 1.0
    recycler_auxiliary_weight: float = 0.25
    deployed_correction_l2_weight: float = 0.01
    deterministic: bool = True

    def __post_init__(self) -> None:
        if self.steps < 1 or self.batch_size < 1 or self.evaluation_batch_size < 1:
            raise ValueError("pilot step and batch counts must be positive")
        rates = (
            self.phenotype_learning_rate,
            self.pattern_learning_rate,
            self.recycler_learning_rate,
            self.gate_learning_rate,
        )
        if any(rate <= 0.0 or not math.isfinite(rate) for rate in rates):
            raise ValueError("pilot learning rates must be finite and positive")
        if (
            self.weight_decay < 0.0
            or self.gradient_clip <= 0.0
            or self.pattern_auxiliary_weight < 0.0
            or not math.isfinite(self.pattern_auxiliary_weight)
            or self.recycler_auxiliary_weight < 0.0
            or not math.isfinite(self.recycler_auxiliary_weight)
            or self.deployed_correction_l2_weight < 0.0
            or not math.isfinite(self.deployed_correction_l2_weight)
        ):
            raise ValueError("pilot regularization values are invalid")


def arena_interface(arena: PrimitiveArena) -> InterfaceSpec:
    schema = arena.instruction_schema
    channels = schema.width + arena.vector_dimension + 1
    return InterfaceSpec(
        key="primitive_arena",
        input_features=schema.max_steps * channels,
        outputs=2,
        source_type=PrimitiveSource.TEMPORAL,
        layout=PrimitiveLayout.SEQUENCE,
        channels=channels,
        length=schema.max_steps,
    )


def arena_features(batch: dict[str, Tensor], arena: PrimitiveArena, device: torch.device) -> Tensor:
    instructions = batch["instructions"].to(device=device, dtype=torch.float32)
    data = batch["data"].to(device=device, dtype=torch.float32)
    schema = arena.instruction_schema
    references = instructions[
        ..., schema.data_reference_offset : schema.data_reference_offset + schema.max_inputs
    ]
    operand_values = references @ data
    active = batch["instruction_mask"].to(device=device, dtype=torch.float32).unsqueeze(-1)
    sequence = torch.cat((instructions, operand_values, active), dim=-1)
    return sequence.flatten(start_dim=1)


def build_pilot_model(
    arena: PrimitiveArena,
    condition: PilotCondition,
    *,
    seed: int,
    device: torch.device,
) -> ThreeBranchPrimitiveOrganism:
    _seed_everything(seed, deterministic=True)
    iterations = 1 if condition is PilotCondition.SOL_T1 else 2
    model = ThreeBranchPrimitiveOrganism(
        [arena_interface(arena)], recycle_iterations=iterations
    ).to(device)
    if condition is PilotCondition.SOL_NO_PATTERN_SHAM:
        with torch.no_grad():
            for gate in model.pattern_fusion_gates.values():
                gate.fill_(-30.0)
                gate.requires_grad_(False)
    return model


def pilot_forward(
    model: ThreeBranchPrimitiveOrganism,
    interface: str,
    values: Tensor,
    condition: PilotCondition,
) -> OrganismOutput:
    """Aplica la intervención piloto sin confundir gate cerrado con ablación real."""

    if condition is not PilotCondition.SOL_NO_PATTERN_SHAM:
        return cast(OrganismOutput, model(interface, values))
    if interface not in model.pattern_branches:
        raise ValueError("pattern sham requires an internal pattern branch")
    with torch.no_grad():
        discarded = cast(Tensor, model.pattern_branches[interface](values))
    return cast(
        OrganismOutput,
        model(interface, values, pattern_override=torch.zeros_like(discarded)),
    )


def run_arena_pilot(
    *,
    seed: int,
    condition: PilotCondition,
    output_path: Path,
    device: torch.device,
    config: ArenaPilotConfig | None = None,
) -> dict[str, Any]:
    """Entrena sólo en discovery y evalúa dos holdouts internos no confirmatorios."""

    if config is None:
        config = ArenaPilotConfig()
    _seed_everything(seed, deterministic=config.deterministic)
    arena = PrimitiveArena()
    model = build_pilot_model(arena, condition, seed=seed, device=device)
    optimizer = _optimizer(model, config)
    train_data = arena.dataset(ArenaSplit.TRAIN_DISCOVERY)
    loader_generator = torch.Generator().manual_seed(seed + 101)
    loader = DataLoader(
        train_data,
        batch_size=config.batch_size,
        shuffle=True,
        generator=loader_generator,
        num_workers=0,
        drop_last=False,
    )
    checkpoints = tuple(sorted({0, config.steps // 4, config.steps // 2, config.steps}))
    curves: dict[str, list[dict[str, float]]] = {
        split.value: [] for split in ArenaSplit
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    _record_scores(model, arena, condition, device, config, 0, curves)
    iterator = iter(loader)
    last_audit: dict[str, object] = {}
    for step in range(1, config.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        model.train()
        values = arena_features(batch, arena, device)
        targets = batch["target"].to(device=device, dtype=torch.long)
        output = pilot_forward(model, "primitive_arena", values, condition)
        main_loss = torch.nn.functional.cross_entropy(output.logits.float(), targets)
        pattern_loss = torch.nn.functional.cross_entropy(
            output.pattern_logits.float(), targets
        )
        recycler_loss = torch.nn.functional.cross_entropy(
            output.pre_recycler_logits.detach().float()
            + output.recycler_logits.float(),
            targets,
        )
        correction_penalty = (
            output.logits.float() - output.pre_recycler_logits.float()
        ).square().mean()
        loss = (
            main_loss
            + config.pattern_auxiliary_weight * pattern_loss
            + config.recycler_auxiliary_weight * recycler_loss
            + config.deployed_correction_l2_weight * correction_penalty
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        if not bool(torch.isfinite(loss.detach())):
            raise FloatingPointError("pilot produced a non-finite loss")
        last_audit = {
            "loss": float(loss.detach().cpu()),
            "main_loss": float(main_loss.detach().cpu()),
            "pattern_auxiliary_loss": float(pattern_loss.detach().cpu()),
            "recycler_auxiliary_loss": float(recycler_loss.detach().cpu()),
            "deployed_correction_l2": float(correction_penalty.detach().cpu()),
            "gradient_norm": float(gradient_norm.detach().cpu()),
            "phenotype_rms": float(output.audit.phenotype_rms.detach().cpu()),
            "pattern_rms": float(output.audit.pattern_rms.detach().cpu()),
            "recycle_rms": float(output.audit.recycle_rms.detach().cpu()),
            "residual_rms": float(output.audit.residual_rms.detach().cpu()),
            "continuation_probability": [
                float(value.detach().cpu())
                for value in output.audit.recycler.continuation_probability
            ],
            "algebra_blueprint_hash": output.audit.recycler.algebra_blueprint_hash,
        }
        if step in checkpoints:
            _record_scores(model, arena, condition, device, config, step, curves)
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
        condition,
        device,
        config,
        config.steps,
        curves,
        append=False,
    )
    state_after = model_state_sha256(model)
    if state_before != state_after:
        raise RuntimeError("frozen pilot evaluation changed model state")
    parameter_groups = {
        name: sum(parameter.numel() for parameter in parameters)
        for name, parameters in model.parameter_groups().items()
    }
    result: dict[str, Any] = {
        "schema": "phase5-sol-arena-pilot-v1",
        "status": "TECHNICAL_DISCOVERY_ONLY",
        "scientific_claims_allowed": False,
        "seed": seed,
        "condition": condition.value,
        "config": asdict(config),
        "training_objective": {
            "revision": "CAUSALLY_ISOLATED_CONSERVATIVE_CORRECTION_V12",
            "main_task_weight": 1.0,
            "pattern_auxiliary_weight": config.pattern_auxiliary_weight,
            "recycler_auxiliary_weight": config.recycler_auxiliary_weight,
            "recycler_auxiliary_base_detached": True,
            "recycler_output_semantics": "GATED_RESIDUAL_LOGIT_CORRECTION",
            "deployed_correction_l2_weight": config.deployed_correction_l2_weight,
            "phenotype_auxiliary_weight": 0.0,
            "auxiliary_head_heritable": False,
            "pattern_sham_replaces_bank_tokens_with_zero": (
                condition is PilotCondition.SOL_NO_PATTERN_SHAM
            ),
            "pattern_sham_forward_executed": (
                condition is PilotCondition.SOL_NO_PATTERN_SHAM
            ),
            "pattern_sham_backward_equalized": False,
        },
        "arena_audit": arena.audit().to_dict(),
        "interface": asdict(arena_interface(arena)),
        "curves": curves,
        "auc": {split: _curve_auc(rows, config.steps) for split, rows in curves.items()},
        "last_training_audit": last_audit,
        "architecture": model.architecture(),
        "parameters": {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            "groups": parameter_groups,
        },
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
            "schema": "phase5-sol-arena-pilot-checkpoint-v1",
            "seed": seed,
            "condition": condition.value,
            "model_state_dict": model.state_dict(),
            "architecture": model.architecture(),
            "arena_spec_hash": arena.arena_spec_hash,
        },
    )
    return result


def summarize_arena_pilots(root: Path, output_path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.json")):
        if path.name.endswith(".sha256.json"):
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("schema") == "phase5-sol-arena-pilot-v1":
            rows.append(cast(dict[str, Any], raw))
    if not rows:
        raise ValueError("no arena pilot results found")
    conditions = sorted({str(row["condition"]) for row in rows})
    summary: dict[str, Any] = {
        "schema": "phase5-sol-arena-pilot-summary-v1",
        "status": "DISCOVERY_SUMMARY_NOT_CONFIRMATORY",
        "scientific_claims_allowed": False,
        "runs": len(rows),
        "conditions": {},
    }
    for condition in conditions:
        selected = [row for row in rows if row["condition"] == condition]
        condition_auc: dict[str, dict[str, float]] = {}
        for split in (item.value for item in ArenaSplit):
            values = [float(row["auc"][split]) for row in selected]
            condition_auc[split] = {
                "mean": statistics.mean(values),
                "minimum": min(values),
                "maximum": max(values),
            }
        cast(dict[str, Any], summary["conditions"])[condition] = {
            "runs": len(selected),
            "auc": condition_auc,
            "mean_wall_seconds": statistics.mean(
                float(row["resources"]["wall_seconds"]) for row in selected
            ),
            "maximum_peak_vram_bytes": max(
                int(row["resources"]["peak_vram_bytes"]) for row in selected
            ),
        }
    write_json_atomic(output_path, summary)
    return summary


def _optimizer(
    model: ThreeBranchPrimitiveOrganism, config: ArenaPilotConfig
) -> torch.optim.Optimizer:
    groups = model.parameter_groups()
    return torch.optim.AdamW(
        [
            {"params": groups["phenotype"], "lr": config.phenotype_learning_rate},
            {"params": groups["patterns"], "lr": config.pattern_learning_rate},
            {"params": groups["recycler"], "lr": config.recycler_learning_rate},
            {"params": groups["homeostatic_gates"], "lr": config.gate_learning_rate},
        ],
        weight_decay=config.weight_decay,
    )


def _record_scores(
    model: ThreeBranchPrimitiveOrganism,
    arena: PrimitiveArena,
    condition: PilotCondition,
    device: torch.device,
    config: ArenaPilotConfig,
    step: int,
    curves: dict[str, list[dict[str, float]]],
    *,
    append: bool = True,
) -> None:
    for split in ArenaSplit:
        score = _accuracy(
            model,
            arena,
            arena.dataset(split),
            condition,
            device,
            config.evaluation_batch_size,
        )
        row = {"step": float(step), "score": score}
        if append:
            curves[split.value].append(row)
        elif curves[split.value] and curves[split.value][-1]["step"] == float(step):
            curves[split.value][-1] = row


def _accuracy(
    model: ThreeBranchPrimitiveOrganism,
    arena: PrimitiveArena,
    dataset: PrimitiveArenaDataset,
    condition: PilotCondition,
    device: torch.device,
    batch_size: int,
) -> float:
    model.eval()
    correct = 0
    total = 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    with torch.inference_mode():
        for batch in loader:
            values = arena_features(batch, arena, device)
            targets = batch["target"].to(device=device, dtype=torch.long)
            logits = pilot_forward(model, "primitive_arena", values, condition).logits
            correct += int((logits.argmax(dim=-1) == targets).sum().item())
            total += len(targets)
    return correct / max(1, total)


def _curve_auc(rows: list[dict[str, float]], maximum_step: int) -> float:
    x = np.asarray([row["step"] / maximum_step for row in rows], dtype=np.float64)
    y = np.asarray([row["score"] for row in rows], dtype=np.float64)
    return float(np.trapezoid(y, x))


def _seed_everything(seed: int, *, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(deterministic)

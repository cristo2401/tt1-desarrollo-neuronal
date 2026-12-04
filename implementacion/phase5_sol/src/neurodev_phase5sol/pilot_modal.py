"""Piloto tecnico continuo A→B→C→A para :mod:`arena_modal`.

El runner es deliberadamente in-memory, de discovery y no confirmatorio. No
lee datos externos, no escribe artefactos y devuelve exclusivamente estructuras
serializables como JSON.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from neurodev_phase5sol.arena import ArenaSplit
from neurodev_phase5sol.arena_modal import (
    ModalArenaDataset,
    ModalFamily,
    ModalPrimitiveArena,
)
from neurodev_phase5sol.checkpoint import model_state_sha256
from neurodev_phase5sol.model import InterfaceSpec, ThreeBranchPrimitiveOrganism
from neurodev_phase5sol.pilot import PilotCondition, pilot_forward
from neurodev_phase5sol.provenance import runtime_provenance


@dataclass(frozen=True, slots=True)
class ModalPilotConfig:
    steps_per_stage: int = 80
    batch_size: int = 64
    phenotype_learning_rate: float = 7.0e-4
    pattern_learning_rate: float = 7.0e-4
    recycler_learning_rate: float = 1.5e-4
    gate_learning_rate: float = 2.0e-4
    weight_decay: float = 8.0e-5
    gradient_clip: float = 3.0
    evaluation_batch_size: int = 256
    evaluation_points_per_stage: int = 4
    arena_pairs_per_template: int = 16
    pattern_auxiliary_weight: float = 1.0
    recycler_auxiliary_weight: float = 0.25
    deployed_correction_l2_weight: float = 0.01
    deterministic: bool = True

    def __post_init__(self) -> None:
        positive_counts = (
            self.steps_per_stage,
            self.batch_size,
            self.evaluation_batch_size,
            self.evaluation_points_per_stage,
            self.arena_pairs_per_template,
        )
        if any(value < 1 for value in positive_counts):
            raise ValueError("modal pilot step, batch and arena counts must be positive")
        rates = (
            self.phenotype_learning_rate,
            self.pattern_learning_rate,
            self.recycler_learning_rate,
            self.gate_learning_rate,
        )
        if any(rate <= 0.0 or not math.isfinite(rate) for rate in rates):
            raise ValueError("modal pilot learning rates must be finite and positive")
        if (
            self.weight_decay < 0.0
            or not math.isfinite(self.weight_decay)
            or self.gradient_clip <= 0.0
            or not math.isfinite(self.gradient_clip)
            or self.pattern_auxiliary_weight < 0.0
            or not math.isfinite(self.pattern_auxiliary_weight)
            or self.recycler_auxiliary_weight < 0.0
            or not math.isfinite(self.recycler_auxiliary_weight)
            or self.deployed_correction_l2_weight < 0.0
            or not math.isfinite(self.deployed_correction_l2_weight)
        ):
            raise ValueError("modal pilot regularization values are invalid")


def build_modal_pilot_model(
    arena: ModalPrimitiveArena,
    condition: PilotCondition,
    *,
    seed: int,
    device: torch.device,
) -> ThreeBranchPrimitiveOrganism:
    """Construye las mismas tres condiciones SOL del piloto algebraico."""

    _seed_everything(seed, deterministic=True)
    iterations = 1 if condition is PilotCondition.SOL_T1 else 2
    interfaces = [arena.interface(family) for family in ModalFamily]
    model = ThreeBranchPrimitiveOrganism(
        interfaces,
        recycle_iterations=iterations,
    ).to(device)
    if condition is PilotCondition.SOL_NO_PATTERN_SHAM:
        with torch.no_grad():
            for gate in model.pattern_fusion_gates.values():
                gate.fill_(-30.0)
                gate.requires_grad_(False)
    return model


def run_modal_pilot(
    *,
    seed: int,
    condition: PilotCondition,
    device: torch.device,
    config: ModalPilotConfig | None = None,
) -> dict[str, Any]:
    """Ejecuta un curriculum continuo A→B→C→A sin crear artefactos.

    Todas las evaluaciones usan ``eval`` + ``inference_mode``, deshabilitan
    escrituras de memoria y verifican el hash completo antes/despues.
    """

    resolved = ModalPilotConfig() if config is None else config
    _seed_everything(seed, deterministic=resolved.deterministic)
    arena = ModalPrimitiveArena(
        pairs_per_template=resolved.arena_pairs_per_template,
    )
    schedule = arena.schedule(ArenaSplit.TRAIN_DISCOVERY)
    schedule_datasets = arena.schedule_datasets(ArenaSplit.TRAIN_DISCOVERY)
    model = build_modal_pilot_model(
        arena,
        condition,
        seed=seed,
        device=device,
    )
    optimizer = _optimizer(model, resolved)
    frozen_checks: list[dict[str, object]] = []
    training_memory_writes = 0
    evaluation_memory_writes = 0
    curves: dict[str, dict[str, list[dict[str, float]]]] = {
        stage.label: {split.value: [] for split in ArenaSplit}
        for stage in schedule.stages
    }
    boundaries: dict[str, dict[str, dict[str, float]]] = {}
    stage_reports: list[dict[str, object]] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    initial_scores, writes = _frozen_matrix(
        model,
        arena,
        condition,
        device,
        resolved.evaluation_batch_size,
        context="boundary:initial",
        checks=frozen_checks,
    )
    evaluation_memory_writes += writes
    boundaries["initial"] = initial_scores
    global_step = 0
    checkpoints = _stage_checkpoints(
        resolved.steps_per_stage,
        resolved.evaluation_points_per_stage,
    )
    for stage, training_dataset in zip(
        schedule.stages,
        schedule_datasets,
        strict=True,
    ):
        stage_curve = curves[stage.label]
        initial_active, writes = _frozen_family_scores(
            model,
            arena,
            stage.family,
            condition,
            device,
            resolved.evaluation_batch_size,
            context=f"stage:{stage.label}:step:0",
            checks=frozen_checks,
        )
        evaluation_memory_writes += writes
        _append_curve_rows(stage_curve, 0, global_step, initial_active)
        loader_generator = torch.Generator().manual_seed(seed + 1_009 * (stage.index + 1))
        loader = DataLoader(
            training_dataset,
            batch_size=resolved.batch_size,
            shuffle=True,
            generator=loader_generator,
            num_workers=0,
            drop_last=False,
        )
        iterator = cast(Iterator[dict[str, Tensor]], iter(loader))
        model_hash_before = model_state_sha256(model)
        last_training_audit: dict[str, object] = {}
        examples_seen = 0
        for stage_step in range(1, resolved.steps_per_stage + 1):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = cast(Iterator[dict[str, Tensor]], iter(loader))
                batch = next(iterator)
            training_audit = _training_update(
                model,
                optimizer,
                training_dataset,
                batch,
                condition,
                device,
                resolved,
            )
            memory_writes = training_audit["memory_writes"]
            if not isinstance(memory_writes, int) or isinstance(memory_writes, bool):
                raise TypeError("training memory write audit must be an integer")
            training_memory_writes += memory_writes
            last_training_audit = training_audit
            examples_seen += int(batch["target"].shape[0])
            global_step += 1
            if stage_step in checkpoints:
                active_scores, writes = _frozen_family_scores(
                    model,
                    arena,
                    stage.family,
                    condition,
                    device,
                    resolved.evaluation_batch_size,
                    context=f"stage:{stage.label}:step:{stage_step}",
                    checks=frozen_checks,
                )
                evaluation_memory_writes += writes
                _append_curve_rows(
                    stage_curve,
                    stage_step,
                    global_step,
                    active_scores,
                )
        model_hash_after = model_state_sha256(model)
        boundary_label = f"after_{stage.label}"
        boundary_scores, writes = _frozen_matrix(
            model,
            arena,
            condition,
            device,
            resolved.evaluation_batch_size,
            context=f"boundary:{boundary_label}",
            checks=frozen_checks,
        )
        evaluation_memory_writes += writes
        boundaries[boundary_label] = boundary_scores
        stage_reports.append(
            {
                "index": stage.index,
                "label": stage.label,
                "family": stage.family.value,
                "interface_key": training_dataset.interface_spec.key,
                "dataset_spec_hash": training_dataset.dataset_spec_hash,
                "updates": resolved.steps_per_stage,
                "examples_seen": examples_seen,
                "global_step_after": global_step,
                "model_hash_before_training": model_hash_before,
                "model_hash_after_training": model_hash_after,
                "last_training_audit": last_training_audit,
            }
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - started
    peak_vram = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
    )
    metrics = _continual_metrics(curves, boundaries, resolved.steps_per_stage)
    mechanism_probes, writes = _mechanism_probe_matrix(
        model,
        arena,
        condition,
        device,
        resolved.evaluation_batch_size,
        checks=frozen_checks,
    )
    evaluation_memory_writes += writes
    parameter_groups = {
        name: sum(parameter.numel() for parameter in parameters)
        for name, parameters in model.parameter_groups().items()
    }
    all_frozen_unchanged = all(bool(check["unchanged"]) for check in frozen_checks)
    final_hash = model_state_sha256(model)
    result: dict[str, Any] = {
        "schema": "phase5-sol-modal-pilot-v1",
        "status": "TECHNICAL_DISCOVERY_ONLY",
        "scientific_claims_allowed": False,
        "seed": seed,
        "condition": condition.value,
        "config": asdict(resolved),
        "training_objective": {
            "revision": "CAUSALLY_ISOLATED_CONSERVATIVE_CORRECTION_V12",
            "main_task_weight": 1.0,
            "pattern_auxiliary_weight": resolved.pattern_auxiliary_weight,
            "recycler_auxiliary_weight": resolved.recycler_auxiliary_weight,
            "recycler_auxiliary_base_detached": True,
            "recycler_output_semantics": "GATED_RESIDUAL_LOGIT_CORRECTION",
            "deployed_correction_l2_weight": resolved.deployed_correction_l2_weight,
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
        "schedule": schedule.to_dict(),
        "arena_spec_hash": arena.arena_spec_hash,
        "arena_audit": arena.audit().to_dict(),
        "interfaces": {
            family.value: _interface_payload(arena.interface(family))
            for family in ModalFamily
        },
        "dataset_hashes": {
            family.value: {
                split.value: arena.dataset(family, split).dataset_spec_hash
                for split in ArenaSplit
            }
            for family in ModalFamily
        },
        "stage_reports": stage_reports,
        "curves": curves,
        "boundary_evaluations": boundaries,
        "metrics": metrics,
        "mechanism_probes": mechanism_probes,
        "architecture": model.architecture(),
        "parameters": {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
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
            "frozen_evaluation_checks": frozen_checks,
            "all_frozen_evaluations_unchanged": all_frozen_unchanged,
            "training_memory_writes": training_memory_writes,
            "evaluation_memory_writes": evaluation_memory_writes,
            "residual_memory_occupied": model.residual_memory.occupied,
            "final_model_hash": final_hash,
            "legacy_data_loaded": False,
            "legacy_validation_or_test_loaded": False,
            "new_external_data_loaded": False,
            "confirmatory_arena_created": False,
            "artifacts_written": False,
        },
    }
    if not all_frozen_unchanged:
        raise RuntimeError("a frozen modal evaluation changed model state")
    if training_memory_writes != 0 or evaluation_memory_writes != 0:
        raise RuntimeError("modal pilot wrote residual memory outside its contract")
    return _json_roundtrip(result)


def _training_update(
    model: ThreeBranchPrimitiveOrganism,
    optimizer: torch.optim.Optimizer,
    dataset: ModalArenaDataset,
    batch: Mapping[str, Tensor],
    condition: PilotCondition,
    device: torch.device,
    config: ModalPilotConfig,
) -> dict[str, object]:
    model.train()
    values = batch["inputs"].to(device=device, dtype=torch.float32)
    targets = batch["target"].to(device=device, dtype=torch.long)
    output = pilot_forward(
        model,
        dataset.interface_spec.key,
        values,
        condition,
    )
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
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        config.gradient_clip,
    )
    optimizer.step()
    if not bool(torch.isfinite(loss.detach())):
        raise FloatingPointError("modal pilot produced a non-finite loss")
    return {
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
        "pattern_gate": float(output.audit.pattern_gate.detach().cpu()),
        "recycle_gate": float(output.audit.recycle_gate.detach().cpu()),
        "residual_gate": float(output.audit.residual_gate.detach().cpu()),
        "memory_writes": output.audit.memory_write.written,
        "memory_write_reason": output.audit.memory_write.reason,
        "algebra_blueprint_hash": output.audit.recycler.algebra_blueprint_hash,
    }


def _frozen_family_scores(
    model: ThreeBranchPrimitiveOrganism,
    arena: ModalPrimitiveArena,
    family: ModalFamily,
    condition: PilotCondition,
    device: torch.device,
    batch_size: int,
    *,
    context: str,
    checks: list[dict[str, object]],
) -> tuple[dict[str, float], int]:
    datasets = {
        split.value: arena.dataset(family, split) for split in ArenaSplit
    }
    return _frozen_scores(
        model,
        datasets,
        condition,
        device,
        batch_size,
        context=context,
        checks=checks,
    )


def _frozen_matrix(
    model: ThreeBranchPrimitiveOrganism,
    arena: ModalPrimitiveArena,
    condition: PilotCondition,
    device: torch.device,
    batch_size: int,
    *,
    context: str,
    checks: list[dict[str, object]],
) -> tuple[dict[str, dict[str, float]], int]:
    flat_datasets = {
        f"{family.value}/{split.value}": arena.dataset(family, split)
        for family in ModalFamily
        for split in ArenaSplit
    }
    flat_scores, writes = _frozen_scores(
        model,
        flat_datasets,
        condition,
        device,
        batch_size,
        context=context,
        checks=checks,
    )
    matrix = {
        family.value: {
            split.value: flat_scores[f"{family.value}/{split.value}"]
            for split in ArenaSplit
        }
        for family in ModalFamily
    }
    return matrix, writes


def _frozen_scores(
    model: ThreeBranchPrimitiveOrganism,
    datasets: Mapping[str, ModalArenaDataset],
    condition: PilotCondition,
    device: torch.device,
    batch_size: int,
    *,
    context: str,
    checks: list[dict[str, object]],
) -> tuple[dict[str, float], int]:
    was_training = model.training
    state_before = model_state_sha256(model)
    model.eval()
    scores: dict[str, float] = {}
    writes = 0
    with torch.inference_mode():
        for name, dataset in datasets.items():
            score, dataset_writes = _accuracy_without_writes(
                model,
                dataset,
                condition,
                device,
                batch_size,
            )
            scores[name] = score
            writes += dataset_writes
    state_after = model_state_sha256(model)
    unchanged = state_before == state_after
    checks.append(
        {
            "context": context,
            "model_hash_before": state_before,
            "model_hash_after": state_after,
            "unchanged": unchanged,
            "memory_writes": writes,
        }
    )
    model.train(was_training)
    if not unchanged:
        raise RuntimeError(f"frozen evaluation changed model state at {context}")
    if writes:
        raise RuntimeError(f"frozen evaluation wrote residual memory at {context}")
    return scores, writes


def _accuracy_without_writes(
    model: ThreeBranchPrimitiveOrganism,
    dataset: ModalArenaDataset,
    condition: PilotCondition,
    device: torch.device,
    batch_size: int,
) -> tuple[float, int]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )
    correct = 0
    total = 0
    writes = 0
    for raw_batch in loader:
        batch = cast(dict[str, Tensor], raw_batch)
        values = batch["inputs"].to(device=device, dtype=torch.float32)
        targets = batch["target"].to(device=device, dtype=torch.long)
        output = pilot_forward(
            model,
            dataset.interface_spec.key,
            values,
            condition,
        )
        correct += int((output.logits.argmax(dim=-1) == targets).sum().item())
        total += int(targets.shape[0])
        writes += output.audit.memory_write.written
    return correct / max(1, total), writes


def _mechanism_probe_matrix(
    model: ThreeBranchPrimitiveOrganism,
    arena: ModalPrimitiveArena,
    condition: PilotCondition,
    device: torch.device,
    batch_size: int,
    *,
    checks: list[dict[str, object]],
) -> tuple[dict[str, dict[str, dict[str, float | None]]], int]:
    was_training = model.training
    original_iterations = model.recycler.iterations
    state_before = model_state_sha256(model)
    model.eval()
    writes = 0
    matrix: dict[str, dict[str, dict[str, float | None]]] = {}
    with torch.inference_mode():
        for family in ModalFamily:
            matrix[family.value] = {}
            for split in ArenaSplit:
                probe, dataset_writes = _probe_dataset(
                    model,
                    arena.dataset(family, split),
                    condition,
                    device,
                    batch_size,
                    original_iterations=original_iterations,
                )
                matrix[family.value][split.value] = probe
                writes += dataset_writes
    model.recycler.iterations = original_iterations
    model.train(was_training)
    state_after = model_state_sha256(model)
    unchanged = state_before == state_after
    checks.append(
        {
            "context": "mechanism_probe_matrix",
            "model_hash_before": state_before,
            "model_hash_after": state_after,
            "unchanged": unchanged,
            "memory_writes": writes,
            "recycler_iterations_restored": model.recycler.iterations
            == original_iterations,
        }
    )
    if not unchanged or model.recycler.iterations != original_iterations:
        raise RuntimeError("modal mechanism probes changed model state")
    if writes:
        raise RuntimeError("modal mechanism probes wrote residual memory")
    return matrix, writes


def _probe_dataset(
    model: ThreeBranchPrimitiveOrganism,
    dataset: ModalArenaDataset,
    condition: PilotCondition,
    device: torch.device,
    batch_size: int,
    *,
    original_iterations: int,
) -> tuple[dict[str, float | None], int]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    totals = {
        "examples": 0,
        "main_correct": 0,
        "pre_recycler_correct": 0,
        "unit_correction_correct": 0,
        "pattern_correct": 0,
        "pattern_ablated_correct": 0,
        "pattern_decision_flips": 0,
        "pattern_logit_l1": 0.0,
        "t1_correct": 0,
        "t1_unit_correction_correct": 0,
        "t1_decision_flips": 0,
        "t1_logit_l1": 0.0,
        "correction_logit_l1": 0.0,
    }
    writes = 0
    for raw_batch in loader:
        batch = cast(dict[str, Tensor], raw_batch)
        values = batch["inputs"].to(device=device, dtype=torch.float32)
        targets = batch["target"].to(device=device, dtype=torch.long)
        model.recycler.iterations = original_iterations
        full = pilot_forward(model, dataset.interface_spec.key, values, condition)
        ablated = pilot_forward(
            model,
            dataset.interface_spec.key,
            values,
            PilotCondition.SOL_NO_PATTERN_SHAM,
        )
        full_decisions = full.logits.argmax(dim=-1)
        ablated_decisions = ablated.logits.argmax(dim=-1)
        count = int(targets.shape[0])
        totals["examples"] += count
        totals["main_correct"] += int((full_decisions == targets).sum().item())
        totals["pre_recycler_correct"] += int(
            (full.pre_recycler_logits.argmax(dim=-1) == targets).sum().item()
        )
        unit_corrected = full.pre_recycler_logits + full.recycler_logits
        totals["unit_correction_correct"] += int(
            (unit_corrected.argmax(dim=-1) == targets).sum().item()
        )
        totals["correction_logit_l1"] += float(full.recycler_logits.abs().sum().item())
        totals["pattern_correct"] += int(
            (full.pattern_logits.argmax(dim=-1) == targets).sum().item()
        )
        totals["pattern_ablated_correct"] += int(
            (ablated_decisions == targets).sum().item()
        )
        totals["pattern_decision_flips"] += int(
            (full_decisions != ablated_decisions).sum().item()
        )
        totals["pattern_logit_l1"] += float(
            (full.logits - ablated.logits).abs().sum().item()
        )
        writes += full.audit.memory_write.written + ablated.audit.memory_write.written
        if original_iterations > 1:
            model.recycler.iterations = 1
            t1 = pilot_forward(model, dataset.interface_spec.key, values, condition)
            t1_decisions = t1.logits.argmax(dim=-1)
            totals["t1_correct"] += int((t1_decisions == targets).sum().item())
            t1_unit_corrected = t1.pre_recycler_logits + t1.recycler_logits
            totals["t1_unit_correction_correct"] += int(
                (t1_unit_corrected.argmax(dim=-1) == targets).sum().item()
            )
            totals["t1_decision_flips"] += int(
                (full_decisions != t1_decisions).sum().item()
            )
            totals["t1_logit_l1"] += float(
                (full.logits - t1.logits).abs().sum().item()
            )
            writes += t1.audit.memory_write.written
    model.recycler.iterations = original_iterations
    examples = int(totals["examples"])
    output_dimension = dataset.interface_spec.outputs
    if examples < 1:
        raise RuntimeError("modal mechanism probe received an empty dataset")
    result: dict[str, float | None] = {
        "main_accuracy": int(totals["main_correct"]) / examples,
        "pre_recycler_accuracy": int(totals["pre_recycler_correct"]) / examples,
        "unit_correction_accuracy": int(totals["unit_correction_correct"]) / examples,
        "unit_correction_accuracy_delta": (
            int(totals["unit_correction_correct"])
            - int(totals["pre_recycler_correct"])
        )
        / examples,
        "correction_mean_abs_logit": float(totals["correction_logit_l1"])
        / (examples * output_dimension),
        "pattern_only_accuracy": int(totals["pattern_correct"]) / examples,
        "pattern_ablated_accuracy": int(totals["pattern_ablated_correct"]) / examples,
        "pattern_accuracy_delta": (
            int(totals["main_correct"])
            - int(totals["pattern_ablated_correct"])
        )
        / examples,
        "pattern_decision_flip_fraction": int(totals["pattern_decision_flips"])
        / examples,
        "pattern_mean_abs_logit_delta": float(totals["pattern_logit_l1"])
        / (examples * output_dimension),
        "t1_accuracy": None,
        "t2_minus_t1_accuracy": None,
        "t1_decision_flip_fraction": None,
        "t1_mean_abs_logit_delta": None,
        "t1_unit_correction_accuracy": None,
        "t2_minus_t1_unit_correction_accuracy": None,
    }
    if original_iterations > 1:
        result.update(
            {
                "t1_accuracy": int(totals["t1_correct"]) / examples,
                "t2_minus_t1_accuracy": (
                    int(totals["main_correct"]) - int(totals["t1_correct"])
                )
                / examples,
                "t1_decision_flip_fraction": int(totals["t1_decision_flips"])
                / examples,
                "t1_mean_abs_logit_delta": float(totals["t1_logit_l1"])
                / (examples * output_dimension),
                "t1_unit_correction_accuracy": int(
                    totals["t1_unit_correction_correct"]
                )
                / examples,
                "t2_minus_t1_unit_correction_accuracy": (
                    int(totals["unit_correction_correct"])
                    - int(totals["t1_unit_correction_correct"])
                )
                / examples,
            }
        )
    return result, writes


def _append_curve_rows(
    curves: dict[str, list[dict[str, float]]],
    stage_step: int,
    global_step: int,
    scores: Mapping[str, float],
) -> None:
    for split in ArenaSplit:
        curves[split.value].append(
            {
                "stage_step": float(stage_step),
                "global_step": float(global_step),
                "score": scores[split.value],
            }
        )


def _continual_metrics(
    curves: Mapping[str, Mapping[str, list[dict[str, float]]]],
    boundaries: Mapping[str, Mapping[str, Mapping[str, float]]],
    steps_per_stage: int,
) -> dict[str, object]:
    adaptation_auc = {
        stage: {
            split: _curve_auc(rows, steps_per_stage)
            for split, rows in split_curves.items()
        }
        for stage, split_curves in curves.items()
    }
    discovery = ArenaSplit.TRAIN_DISCOVERY.value
    grid = ModalFamily.GRID_RELATION.value
    temporal = ModalFamily.TEMPORAL_ORDER.value
    after_a = boundaries["after_A_initial"]
    after_b = boundaries["after_B_interference"]
    after_c = boundaries["after_C_interference"]
    after_return = boundaries["after_A_return"]
    a_reference = after_a[grid][discovery]
    a_after_b = after_b[grid][discovery]
    a_after_c = after_c[grid][discovery]
    b_reference = after_b[temporal][discovery]
    b_after_c = after_c[temporal][discovery]
    return_curve = curves["A_return"][discovery]
    a_final = after_return[grid][discovery]
    return {
        "adaptation_auc": adaptation_auc,
        "retention": {
            "A_after_B": _retention_metric(a_reference, a_after_b),
            "A_after_C": _retention_metric(a_reference, a_after_c),
            "B_after_C": _retention_metric(b_reference, b_after_c),
        },
        "recovery": {
            "A_return_auc": _curve_auc(return_curve, steps_per_stage),
            "A_return_gain_auc": _curve_gain_auc(
                return_curve,
                steps_per_stage,
                a_after_c,
            ),
            "pre_return_accuracy": a_after_c,
            "post_return_accuracy": a_final,
            "first_A_reference_accuracy": a_reference,
            "absolute_recovery": a_final - a_after_c,
            "fraction_of_gap_recovered": _recovered_fraction(
                a_reference,
                a_after_c,
                a_final,
            ),
        },
    }


def _retention_metric(reference: float, observed: float) -> dict[str, float | None]:
    ratio = observed / reference if reference > 0.0 else None
    return {
        "reference_accuracy": reference,
        "observed_accuracy": observed,
        "absolute_delta": observed - reference,
        "retention_ratio": ratio,
    }


def _recovered_fraction(
    reference: float,
    pre_return: float,
    post_return: float,
) -> float | None:
    gap = reference - pre_return
    if gap <= 1.0e-12:
        return None
    return (post_return - pre_return) / gap


def _curve_auc(rows: list[dict[str, float]], maximum_step: int) -> float:
    if len(rows) < 2 or maximum_step < 1:
        raise ValueError("AUC requires at least two rows and a positive stage length")
    area = 0.0
    for first, second in pairwise(rows):
        delta = (second["stage_step"] - first["stage_step"]) / maximum_step
        area += delta * (first["score"] + second["score"]) / 2.0
    return area


def _curve_gain_auc(
    rows: list[dict[str, float]],
    maximum_step: int,
    baseline: float,
) -> float:
    adjusted = [
        {
            "stage_step": row["stage_step"],
            "global_step": row["global_step"],
            "score": row["score"] - baseline,
        }
        for row in rows
    ]
    return _curve_auc(adjusted, maximum_step)


def _stage_checkpoints(steps: int, points: int) -> frozenset[int]:
    checkpoints = {
        max(1, round(index * steps / points)) for index in range(1, points + 1)
    }
    checkpoints.add(steps)
    return frozenset(checkpoints)


def _optimizer(
    model: ThreeBranchPrimitiveOrganism,
    config: ModalPilotConfig,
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


def _interface_payload(spec: InterfaceSpec) -> dict[str, object]:
    return {
        "key": spec.key,
        "input_features": spec.input_features,
        "outputs": spec.outputs,
        "source_type": spec.source_type.name,
        "layout": spec.layout.name,
        "channels": spec.channels,
        "length": spec.length,
        "height": spec.height,
        "width": spec.width,
    }


def _json_roundtrip(payload: Mapping[str, Any]) -> dict[str, Any]:
    serialized = json.dumps(payload, sort_keys=True, allow_nan=False)
    decoded = json.loads(serialized)
    if not isinstance(decoded, dict):
        raise TypeError("modal pilot JSON root must remain an object")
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
    "ModalPilotConfig",
    "build_modal_pilot_model",
    "run_modal_pilot",
]

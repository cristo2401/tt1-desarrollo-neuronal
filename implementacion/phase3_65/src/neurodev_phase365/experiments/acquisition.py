"""Primera pasada de una vida heterogénea: aprender, crecer, podar y medir."""

from __future__ import annotations

import json
import os
import platform
import socket
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn

from neurodev_phase365.controller import GrowthController
from neurodev_phase365.data import FamilyDataset, IndexBatchStream
from neurodev_phase365.io import (
    load_checkpoint,
    save_checkpoint,
    sha256_file,
    source_tree_hash,
    write_json,
)
from neurodev_phase365.metrics import Evaluation, memory_summary, summarize_predictions
from neurodev_phase365.models import HeterogeneousOrganism, tensor_state_sha256

CONDITIONS = ("SHARED_ADAPTIVE", "SHARED_STATIC", "SHARED_FROZEN", "ISOLATED_ORACLE")


def load_config(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def load_families(config: dict[str, Any], project: Path) -> dict[str, FamilyDataset]:
    families: dict[str, FamilyDataset] = {}
    for name in config["sequence"]:
        raw = Path(str(config["manifests"][name]))
        manifest = raw.resolve() if raw.is_absolute() else (project / raw).resolve()
        families[str(name)] = FamilyDataset.load(str(name), manifest)
    return families


def validate_config(config: dict[str, Any], project: Path) -> dict[str, FamilyDataset]:
    if config.get("schema_version") != "3.65.0":
        raise ValueError("Phase 3.65 requires schema 3.65.0")
    if tuple(config["sequence"]) != ("text20", "har", "k49lt", "cifar100"):
        raise ValueError("canonical family order changed")
    widths = tuple(int(value) for value in config["branch_widths"])
    if tuple(sorted(widths)) != widths or len(set(widths)) != len(widths):
        raise ValueError("branch widths must be strictly increasing")
    if int(config["report_interval"]) % int(config["diagnostic_interval"]):
        raise ValueError("report interval must be a diagnostic multiple")
    return load_families(config, project)


def execute_acquisition(
    config: dict[str, Any],
    project: Path,
    *,
    condition: str,
    seed: int,
    device: torch.device,
) -> Path:
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    families = validate_config(config, project)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    _seed_everything(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    model = HeterogeneousOrganism(
        int(config["latent_width"]), isolated=condition == "ISOLATED_ORACLE"
    ).to(device)
    controller = GrowthController(
        tuple(int(value) for value in config["branch_widths"]),
        warmup=int(config["warmup_steps"]),
        cooldown=int(config["cooldown_steps"]),
        persistence=int(config["persistence_windows"]),
        plateau_window=int(config["plateau_window"]),
        plateau_relative_improvement=float(config["plateau_relative_improvement"]),
        retention_trigger=float(config["retention_loss_trigger"]),
    )
    run_id = f"p365_{int(time.time() * 1000)}_{uuid.uuid4().hex[:10]}"
    run_dir = project / "runs" / run_id
    (run_dir / "checkpoints").mkdir(parents=True)
    manifest_paths = {
        name: (project / str(config["manifests"][name])).resolve()
        for name in config["sequence"]
    }
    manifest = {
        "schema_version": "3.65.0",
        "run_id": run_id,
        "condition": condition,
        "seed": seed,
        "device": str(device),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "mamba_environment": os.environ.get("CONDA_DEFAULT_ENV"),
        "source_tree_sha256": source_tree_hash(project),
        "protocol_sha256": sha256_file(project / "docs" / "PROTOCOL.md"),
        "config_sha256": sha256_file(project / "configs" / "canonical.json"),
        "data_manifest_sha256": {
            name: sha256_file(path) for name, path in manifest_paths.items()
        },
        "validation_accessed": False,
        "task_aware": True,
    }
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "resolved_config.json", config)

    matrix: list[list[float]] = []
    stages: list[dict[str, Any]] = []
    growth_events: list[dict[str, Any]] = []
    prune_events: list[dict[str, Any]] = []
    tombstones: list[dict[str, Any]] = []
    parameter_steps = 0
    training_macs = 0
    optimizer_steps = 0
    max_function_delta = 0.0
    started = time.perf_counter()
    sequence = [str(item) for item in config["sequence"]]

    for stage, name in enumerate(sequence):
        family = families[name]
        model.add_family(name, family.input_features, family.classes)
        model.to(device)
        if condition == "SHARED_FROZEN" and stage > 0:
            model.freeze_shared()
        optimizer = _optimizer(model, config)
        controller.start_stage()
        batches = IndexBatchStream(
            family.indices("train"), int(config["batch_size"]), seed + 10_000 * (stage + 1)
        )
        trace: list[dict[str, Any]] = []
        stage_started = time.perf_counter()
        for step in range(1, int(config["steps"][name]) + 1):
            indices = batches.next_indices()
            observations = family.observations(indices).to(device, non_blocking=True)
            targets = family.labels(indices).to(device, non_blocking=True)
            weights = family.partitions.class_weights.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(name, observations)
            loss = nn.functional.cross_entropy(logits, targets, weight=weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in {name} step {step}")
            loss.backward()  # type: ignore[no-untyped-call]
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("non-finite gradient")
            optimizer.step()
            optimizer_steps += 1
            parameter_steps += model.active_parameters
            training_macs += 3 * model.macs_per_example(name) * len(targets)

            if step % int(config["diagnostic_interval"]) == 0:
                current = evaluate(model, family, "development", device)
                retention_loss = _retention_loss(model, families, sequence, matrix, stage, device)
                diagnostic = controller.diagnose(
                    step,
                    current.balanced_accuracy,
                    float(config["targets"][name]),
                    retention_loss,
                )
                trace.append({"event": "DIAGNOSTIC", **asdict(diagnostic)})
                if condition == "SHARED_ADAPTIVE" and diagnostic.grow:
                    width = controller.commit(step)
                    added = 2 * int(config["latent_width"]) * width + width + int(
                        config["latent_width"]
                    )
                    if model.active_parameters + added <= int(config["hard_parameter_cap"]):
                        before = _probe_logits(model, families, sequence[: stage + 1], device)
                        spec, branch = model.add_branch(width, stage)
                        branch.to(device)
                        optimizer.add_param_group({"params": list(branch.parameters())})
                        after = _probe_logits(model, families, sequence[: stage + 1], device)
                        delta = _maximum_delta(before, after)
                        max_function_delta = max(max_function_delta, delta)
                        if delta > 1e-7:
                            raise RuntimeError(f"growth changed function by {delta}")
                        growth_events.append(
                            {
                                "stage": stage,
                                "family": name,
                                "step": step,
                                "width": width,
                                "branch": asdict(spec),
                                "function_delta": delta,
                                "parameters_after": model.active_parameters,
                                "retention_loss": retention_loss,
                            }
                        )
                if step % int(config["report_interval"]) == 0:
                    print(
                        f"[3.65/{condition} seed={seed}] family={name} "
                        f"step={step} dev={current.balanced_accuracy:.3f} "
                        f"branches={len(model.branches)} params={model.active_parameters:,}",
                        flush=True,
                    )

        pre_prune = evaluate_seen(model, families, sequence[: stage + 1], "development", device)
        if condition == "SHARED_ADAPTIVE":
            optimizer, events, removed = _prune(
                model, config, families, sequence[: stage + 1], stage, device
            )
            prune_events.extend(events)
            tombstones.extend(removed)
        post_prune = evaluate_seen(model, families, sequence[: stage + 1], "development", device)
        matrix.append(post_prune)
        row = {
            "stage": stage,
            "family": name,
            "wall_seconds": time.perf_counter() - stage_started,
            "pre_prune": pre_prune,
            "post_prune": post_prune,
            "architecture": model.architecture(),
            "trace": trace,
        }
        stages.append(row)
        write_json(run_dir / f"stage_{stage:02d}.json", row)
        save_checkpoint(
            run_dir / "checkpoints" / f"after_stage_{stage:02d}.pt",
            model,
            config=config,
            stage=stage,
            matrix=matrix,
            tombstones=tombstones,
        )

    save_checkpoint(
        run_dir / "final.pt",
        model,
        config=config,
        stage=len(sequence) - 1,
        matrix=matrix,
        tombstones=tombstones,
    )
    restored, _ = load_checkpoint(run_dir / "final.pt", device)
    original_probe = _probe_logits(model, families, sequence, device)
    restored_probe = _probe_logits(restored, families, sequence, device)
    checkpoint_delta = _maximum_delta(original_probe, restored_probe)
    if checkpoint_delta > 1e-7:
        raise RuntimeError(f"checkpoint restore changed function by {checkpoint_delta}")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    chances = [1.0 / families[name].classes for name in sequence]
    summary = {
        "schema_version": "3.65.0",
        "run_id": run_id,
        "condition": condition,
        "seed": seed,
        "sequence": sequence,
        "development_matrix": matrix,
        "memory": memory_summary(matrix, chances),
        "architecture_final": model.architecture(),
        "growth_events": growth_events,
        "prune_events": prune_events,
        "tombstones": tombstones,
        "max_growth_function_delta": max_function_delta,
        "checkpoint_restore_delta": checkpoint_delta,
        "checkpoint_restore_verified": True,
        "optimizer_steps": optimizer_steps,
        "parameter_steps": parameter_steps,
        "training_macs": training_macs,
        "wall_seconds": time.perf_counter() - started,
        "peak_vram_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        ),
        "validation_accessed": False,
        "task_aware": True,
        "stages": stages,
    }
    write_json(run_dir / "summary.json", summary)
    return run_dir


def evaluate(
    model: HeterogeneousOrganism,
    family: FamilyDataset,
    split: str,
    device: torch.device,
    *,
    batch_size: int = 1024,
) -> Evaluation:
    indices = family.indices(split)
    logits_parts: list[Tensor] = []
    target_parts: list[Tensor] = []
    losses = 0.0
    count = 0
    was_training = model.training
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            observations = family.observations(selected).to(device)
            targets = family.labels(selected).to(device)
            logits = model(family.name, observations)
            loss = nn.functional.cross_entropy(logits, targets, reduction="sum")
            losses += float(loss.item())
            count += len(targets)
            logits_parts.append(logits.cpu())
            target_parts.append(targets.cpu())
    model.train(was_training)
    return summarize_predictions(
        torch.cat(logits_parts), torch.cat(target_parts), losses / count, family.classes
    )


def evaluate_seen(
    model: HeterogeneousOrganism,
    families: dict[str, FamilyDataset],
    names: list[str],
    split: str,
    device: torch.device,
) -> list[float]:
    return [evaluate(model, families[name], split, device).balanced_accuracy for name in names]


def _retention_loss(
    model: HeterogeneousOrganism,
    families: dict[str, FamilyDataset],
    sequence: list[str],
    matrix: list[list[float]],
    stage: int,
    device: torch.device,
) -> float:
    if stage == 0:
        return 0.0
    current = evaluate_seen(model, families, sequence[:stage], "development", device)
    baselines = [matrix[index][index] for index in range(stage)]
    return max(
        max(0.0, (base - value) / max(base, 1e-12))
        for base, value in zip(baselines, current, strict=True)
    )


def _prune(
    model: HeterogeneousOrganism,
    config: dict[str, Any],
    families: dict[str, FamilyDataset],
    names: list[str],
    stage: int,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, list[dict[str, Any]], list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    tombstones: list[dict[str, Any]] = []
    index = 0
    while index < len(model.branches):
        spec = model.branch_specs[index]
        if spec.birth_stage >= stage:
            index += 1
            continue
        baseline = evaluate_seen(model, families, names, "development", device)
        model.disable_branch(index, True)
        ablated = evaluate_seen(model, families, names, "development", device)
        damage = max(base - value for base, value in zip(baseline, ablated, strict=True))
        accepted = damage <= float(config["maximum_prune_damage"])
        event = {
            "stage": stage,
            "branch": asdict(spec),
            "baseline": baseline,
            "ablated": ablated,
            "maximum_damage": damage,
            "accepted": accepted,
        }
        if accepted:
            removed, state = model.remove_branch(index)
            tombstones.append(
                {"branch": asdict(removed), "state_sha256": tensor_state_sha256(state)}
            )
        else:
            model.disable_branch(index, False)
            index += 1
        events.append(event)
    return _optimizer(model, config), events, tombstones


def _probe_logits(
    model: HeterogeneousOrganism,
    families: dict[str, FamilyDataset],
    names: list[str],
    device: torch.device,
) -> dict[str, Tensor]:
    result: dict[str, Tensor] = {}
    with torch.inference_mode():
        for name in names:
            family = families[name]
            indices = family.indices("development")[:64]
            result[name] = model(name, family.observations(indices).to(device)).detach().cpu()
    return result


def _maximum_delta(before: dict[str, Tensor], after: dict[str, Tensor]) -> float:
    return max(float((before[name] - after[name]).abs().max().item()) for name in before)


def _optimizer(model: HeterogeneousOrganism, config: dict[str, Any]) -> torch.optim.Optimizer:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return torch.optim.AdamW(
        parameters,
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )


def _seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=False)

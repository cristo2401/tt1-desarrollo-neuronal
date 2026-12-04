"""Focused cross-fragment memory experiment for Phase 5-SOL.1.

This pilot isolates whether the resident gated-memory primitive can carry information between
two model calls and whether its learned genome accelerates a fresh body.  It is retrospective
mechanistic discovery, not the ecological or confirmatory campaign.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from neurodev_phase5sol.primitives import (
    PrimitiveBatch,
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
)
from torch import Tensor
from torch.nn import functional

from .arena import DiscoverySplit
from .contracts import EpisodicMemoryState, SkillKind, canonical_coords
from .episodic_arena import EpisodicMemoryDataset
from .genome import LearnedGenome
from .phenotype import FreshPhenotype, GenomePhenotypeOrganism, ImplantationPlan
from .transactions import state_sha256


class MemoryCondition(StrEnum):
    EPISODIC = "EPISODIC"
    STATELESS = "STATELESS"
    SHUFFLED_STATE = "SHUFFLED_STATE"
    NO_MEMORY = "NO_MEMORY"


@dataclass(frozen=True, slots=True)
class MemoryPilotConfig:
    pairs: int = 32
    batch_size: int = 32
    acquisition_updates: int = 160
    recovery_updates: int = 80
    evaluation_interval: int = 20
    phenotype_learning_rate: float = 7e-4
    genome_learning_rate: float = 2e-4
    regulator_learning_rate: float = 5e-3
    weight_decay: float = 8e-5
    gradient_clip: float = 3.0

    def __post_init__(self) -> None:
        integers = (
            self.pairs,
            self.batch_size,
            self.acquisition_updates,
            self.recovery_updates,
            self.evaluation_interval,
        )
        if any(value < 1 for value in integers):
            raise ValueError("memory pilot counts must be positive")
        scales = (
            self.phenotype_learning_rate,
            self.genome_learning_rate,
            self.regulator_learning_rate,
            self.gradient_clip,
        )
        if any(not math.isfinite(value) or value <= 0.0 for value in scales):
            raise ValueError("memory pilot optimization scales must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("memory pilot weight decay must be finite and non-negative")


def _seed_everything(seed: int) -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build(
    seed: int,
    device: torch.device,
    config: MemoryPilotConfig,
) -> tuple[GenomePhenotypeOrganism, torch.optim.Optimizer]:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = GenomePhenotypeOrganism(LearnedGenome(), FreshPhenotype(2)).to(device)
    groups = model.parameter_groups()
    regulator_ids = {id(model.genome.regulation)}
    slow_heritable = [
        parameter for parameter in groups["heritable"] if id(parameter) not in regulator_ids
    ]
    regulators = [
        parameter for parameter in groups["heritable"] if id(parameter) in regulator_ids
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": groups["fresh"], "lr": config.phenotype_learning_rate},
            {"params": slow_heritable, "lr": config.genome_learning_rate},
            {"params": regulators, "lr": config.regulator_learning_rate},
        ],
        weight_decay=config.weight_decay,
    )
    return model, optimizer


def _primitive(tokens: Tensor, valid: Tensor, device: torch.device) -> PrimitiveBatch:
    values = tokens.to(device)
    mask = valid.to(device)
    return primitive_batch(
        values,
        role=PrimitiveRole.PHENOTYPE,
        layout=PrimitiveLayout.SEQUENCE,
        source_type=PrimitiveSource.TEMPORAL,
        valid=mask,
        coords=canonical_coords(PrimitiveLayout.SEQUENCE, values.shape[0], like=values),
    )


def _episode_logits(
    model: GenomePhenotypeOrganism,
    batch: dict[str, Tensor],
    condition: MemoryCondition,
    device: torch.device,
    *,
    shuffle_generator: torch.Generator,
) -> tuple[Tensor, float]:
    context = _primitive(batch["context_tokens"], batch["context_valid"], device)
    query = _primitive(batch["query_tokens"], batch["query_valid"], device)
    plan = (
        ImplantationPlan()
        if condition is MemoryCondition.NO_MEMORY
        else ImplantationPlan((SkillKind.GATED_MEMORY,))
    )
    context_output = model(context, plan)
    memory = context_output.next_memory
    if memory is None:
        memory = EpisodicMemoryState.zeros(context.batch_size, like=context.values)
    if condition in {MemoryCondition.STATELESS, MemoryCondition.NO_MEMORY}:
        memory = memory.reset()
    elif condition is MemoryCondition.SHUFFLED_STATE:
        permutation = torch.randperm(
            context.batch_size,
            generator=shuffle_generator,
            device="cpu",
        ).to(memory.values.device)
        memory = EpisodicMemoryState(memory.values[permutation])
    query_output = model(query, plan, memory)
    return query_output.logits, float(memory.values.detach().square().mean().sqrt().item())


def _collate(dataset: EpisodicMemoryDataset, indices: Tensor) -> dict[str, Tensor]:
    samples = [dataset[int(index)] for index in indices.tolist()]
    return {key: torch.stack([sample[key] for sample in samples]) for key in samples[0]}


def _evaluate(
    model: GenomePhenotypeOrganism,
    dataset: EpisodicMemoryDataset,
    condition: MemoryCondition,
    device: torch.device,
    batch_size: int,
    *,
    seed: int,
) -> tuple[float, float, float]:
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    loss_total = 0.0
    state_norm_total = 0.0
    generator = torch.Generator().manual_seed(seed)
    with torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            indices = torch.arange(start, min(start + batch_size, len(dataset)))
            batch = _collate(dataset, indices)
            logits, state_norm = _episode_logits(
                model, batch, condition, device, shuffle_generator=generator
            )
            target = batch["target"].to(device)
            loss_total += float(functional.cross_entropy(logits, target, reduction="sum").item())
            correct += int((logits.argmax(dim=1) == target).sum().item())
            total += target.numel()
            state_norm_total += state_norm * target.numel()
    model.train(was_training)
    return correct / total, loss_total / total, state_norm_total / total


def _train_curve(
    model: GenomePhenotypeOrganism,
    optimizer: torch.optim.Optimizer,
    train: EpisodicMemoryDataset,
    report: EpisodicMemoryDataset,
    condition: MemoryCondition,
    updates: int,
    config: MemoryPilotConfig,
    device: torch.device,
    *,
    seed: int,
) -> list[tuple[int, float]]:
    generator = torch.Generator().manual_seed(seed)
    shuffle_generator = torch.Generator().manual_seed(seed + 1)
    order = torch.randperm(len(train), generator=generator)
    position = 0
    initial, _, _ = _evaluate(
        model, report, condition, device, config.batch_size, seed=seed + 2
    )
    curve = [(0, initial)]
    model.train()
    for update in range(1, updates + 1):
        if position + config.batch_size > len(order):
            order = torch.randperm(len(train), generator=generator)
            position = 0
        indices = order[position : position + config.batch_size]
        position += config.batch_size
        batch = _collate(train, indices)
        target = batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = _episode_logits(
            model,
            batch,
            condition,
            device,
            shuffle_generator=shuffle_generator,
        )
        loss = functional.cross_entropy(logits, target)
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        if update % config.evaluation_interval == 0 or update == updates:
            score, _, _ = _evaluate(
                model,
                report,
                condition,
                device,
                config.batch_size,
                seed=seed + 2,
            )
            curve.append((update, score))
    return curve


def _auc(curve: list[tuple[int, float]]) -> float:
    if len(curve) == 1:
        return curve[0][1]
    span = curve[-1][0] - curve[0][0]
    if span <= 0:
        return curve[-1][1]
    area = sum(
        (right_step - left_step) * (left_value + right_value) / 2.0
        for (left_step, left_value), (right_step, right_value) in pairwise(curve)
    )
    return area / span


def run_memory_pilot(
    *,
    seed: int,
    condition: MemoryCondition,
    device: torch.device | str,
    config: MemoryPilotConfig | None = None,
) -> dict[str, Any]:
    """Run acquisition, frozen inference and paired inherited/reset recovery."""

    resolved = MemoryPilotConfig() if config is None else config
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    _seed_everything(seed)
    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)
        torch.cuda.synchronize(target_device)
    started = time.perf_counter()
    datasets = {
        split: EpisodicMemoryDataset(
            split,
            generation_seed=seed + 5_911_901,
            pairs=resolved.pairs,
        )
        for split in DiscoverySplit
    }
    for dataset in datasets.values():
        dataset.audit_integrity()
    source, source_optimizer = _build(seed + 1_000, target_device, resolved)
    acquisition_curve = _train_curve(
        source,
        source_optimizer,
        datasets[DiscoverySplit.TRAIN],
        datasets[DiscoverySplit.ACQUISITION_REPORT],
        condition,
        resolved.acquisition_updates,
        resolved,
        target_device,
        seed=seed + 2_000,
    )
    frozen_before = state_sha256(source.state_dict())
    frozen_score, frozen_loss, state_norm = _evaluate(
        source,
        datasets[DiscoverySplit.FROZEN_INFERENCE],
        condition,
        target_device,
        resolved.batch_size,
        seed=seed + 3_000,
    )
    frozen_after = state_sha256(source.state_dict())
    if frozen_before != frozen_after:
        raise RuntimeError("memory pilot frozen evaluation mutated model state")

    inherited, inherited_optimizer = _build(seed + 4_000, target_device, resolved)
    reset, reset_optimizer = _build(seed + 4_000, target_device, resolved)
    inherited.genome.load_state_dict(source.genome.heritable_state_dict(), strict=True)
    initial_pair_hash = state_sha256(
        {
            "inherited_phenotype": inherited.phenotype.state_dict(),
            "reset_phenotype": reset.phenotype.state_dict(),
        }
    )
    if any(
        not torch.equal(left, right)
        for left, right in zip(
            inherited.phenotype.state_dict().values(),
            reset.phenotype.state_dict().values(),
            strict=True,
        )
    ):
        raise RuntimeError("paired recovery phenotypes are not identical")
    inherited_curve = _train_curve(
        inherited,
        inherited_optimizer,
        datasets[DiscoverySplit.FRESH_BODY_RECOVERY],
        datasets[DiscoverySplit.INNER_PROBE],
        condition,
        resolved.recovery_updates,
        resolved,
        target_device,
        seed=seed + 5_000,
    )
    reset_curve = _train_curve(
        reset,
        reset_optimizer,
        datasets[DiscoverySplit.FRESH_BODY_RECOVERY],
        datasets[DiscoverySplit.INNER_PROBE],
        condition,
        resolved.recovery_updates,
        resolved,
        target_device,
        seed=seed + 5_000,
    )
    memory_index = tuple(SkillKind).index(SkillKind.GATED_MEMORY)
    source_memory_gain = float(
        torch.tanh(source.genome.regulation[memory_index]).detach().cpu().item()
    )
    inherited_memory_gain = float(
        torch.tanh(inherited.genome.regulation[memory_index]).detach().cpu().item()
    )
    reset_memory_gain = float(
        torch.tanh(reset.genome.regulation[memory_index]).detach().cpu().item()
    )
    if target_device.type == "cuda":
        torch.cuda.synchronize(target_device)
    wall_seconds = time.perf_counter() - started
    source_root = Path(__file__).resolve().parent
    source_digest = hashlib.sha256()
    for source_file in sorted(source_root.glob("*.py")):
        source_digest.update(source_file.name.encode())
        source_digest.update(source_file.read_bytes())
    payload: dict[str, Any] = {
        "schema_version": "phase5-sol1-episodic-memory-pilot-v1",
        "phase": "5-SOL.1",
        "status": "RETROSPECTIVE_MECHANISTIC_DISCOVERY",
        "results_observed": True,
        "confirmatory_claims_allowed": False,
        "external_suite_accessed": False,
        "seed": seed,
        "condition": condition.value,
        "config": asdict(resolved),
        "config_sha256": state_sha256(asdict(resolved)),
        "source_sha256": source_digest.hexdigest(),
        "datasets": {split.value: dataset.dataset_hash for split, dataset in datasets.items()},
        "acquisition_curve": acquisition_curve,
        "acquisition_auc": _auc(acquisition_curve),
        "frozen_accuracy": frozen_score,
        "frozen_loss": frozen_loss,
        "episodic_state_rms": state_norm,
        "memory_regulation_gain": source_memory_gain,
        "frozen_state_sha256_before": frozen_before,
        "frozen_state_sha256_after": frozen_after,
        "recovery": {
            "fresh_body_pair_sha256": initial_pair_hash,
            "inherited_curve": inherited_curve,
            "reset_curve": reset_curve,
            "inherited_auc": _auc(inherited_curve),
            "reset_auc": _auc(reset_curve),
            "paired_auc_delta": _auc(inherited_curve) - _auc(reset_curve),
            "inherited_memory_regulation_gain": inherited_memory_gain,
            "reset_memory_regulation_gain": reset_memory_gain,
        },
        "resident_parameters": sum(parameter.numel() for parameter in source.parameters()),
        "runtime": {
            "device": str(target_device),
            "wall_seconds": wall_seconds,
            "peak_vram_bytes": (
                int(torch.cuda.max_memory_allocated(target_device))
                if target_device.type == "cuda"
                else 0
            ),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "episodic_memory_crosses_batches": False,
        "episodic_memory_crosses_fragments": True,
        "notes": [
            "Query tensors are bitwise paired across opposite targets.",
            "Episodic state crosses context/query calls but is reset for each independent episode.",
        ],
    }
    # Exercise strict JSON compatibility without writing an artifact implicitly.
    encoded = json.dumps(
        cast(object, payload), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    payload["artifact_payload_sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    return payload


def write_memory_pilot(
    output_root: Path,
    *,
    seed: int,
    condition: MemoryCondition,
    device: torch.device | str,
    config: MemoryPilotConfig | None = None,
) -> tuple[Path, str]:
    """Write one complete artifact atomically without ever replacing an existing run."""

    destination = output_root.resolve() / f"seed_{seed}__{condition.value}.json"
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite memory pilot: {destination}")
    payload = run_memory_pilot(
        seed=seed,
        condition=condition,
        device=device,
        config=config,
    )
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        # A hard link is an atomic create-if-absent operation on the same filesystem.
        os.link(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    return destination, digest

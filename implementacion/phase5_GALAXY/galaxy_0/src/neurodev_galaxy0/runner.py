"""End-to-end GALAXY.0 discovery campaign."""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from neurodev_phase5sol.primitives import PrimitiveLayout
from neurodev_phase5sol1.arena import Capability, CapabilityDataset, DiscoverySplit

from .arena import FEATURE_NAMES, ProbeSignature, probe_layout, visible_probe_signature
from .contracts import (
    ACTION_ORDER,
    ActionKind,
    Galaxy0Config,
    SelectionCondition,
    canonical_sha256,
    legal_actions,
)
from .controller import ControllerDecision, SupportAwareController, TrainingExample
from .experiment import TrialResult, paired_batch_schedule, run_trial
from .transactions import validate_transaction


@dataclass(frozen=True, slots=True)
class EpisodeTrials:
    seed: int
    capability: Capability
    layout: PrimitiveLayout
    signature: ProbeSignature
    arena_hashes: dict[str, str]
    trials: dict[ActionKind, TrialResult]

    def training_example(self) -> TrainingExample:
        noop = self.trials[ActionKind.NOOP].utility
        advantages = tuple(
            self.trials[action].utility - noop if action in self.trials else 0.0
            for action in ACTION_ORDER
        )
        legal = tuple(action in self.trials for action in ACTION_ORDER)
        return TrainingExample(self.signature, advantages, legal)

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "capability": self.capability.value,
            "layout": self.layout.name,
            "signature": self.signature.to_dict(),
            "arena_hashes": self.arena_hashes,
            "trials": {action.value: result.to_dict() for action, result in self.trials.items()},
        }


def run_campaign(
    config: Galaxy0Config,
    *,
    device: torch.device,
) -> tuple[dict[str, object], dict[str, object]]:
    _set_seed(config.discovery_seeds[0])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    source_before = source_tree_sha256()
    discovery: list[EpisodeTrials] = []
    for seed in config.discovery_seeds:
        for capability in Capability:
            discovery.append(_run_episode(seed, capability, config, device))

    controller = SupportAwareController(config, device=device)
    fit_audit = controller.fit(
        [episode.training_example() for episode in discovery],
        seed=config.discovery_seeds[0] + 4_001,
    )

    evaluation: list[dict[str, object]] = []
    for seed in config.evaluation_seeds:
        for capability in Capability:
            episode = _run_episode(seed, capability, config, device)
            evaluation.extend(_evaluate_conditions(episode, controller, config))

    source_after = source_tree_sha256()
    if source_before != source_after:
        raise RuntimeError("GALAXY.0 source tree changed during campaign")
    payload: dict[str, object] = {
        "schema": "phase5-galaxy0-campaign-v1",
        "phase": "5-GALAXY.0",
        "status": "RETROSPECTIVE_DISCOVERY_COMPLETE",
        "config": config.to_dict(),
        "config_sha256": config.sha256(),
        "source_tree_sha256": source_before,
        "upstream": upstream_provenance(),
        "device": str(device),
        "feature_contract": {
            "feature_names": list(FEATURE_NAMES),
            "identity_fields_prohibited": [
                "capability_id",
                "family_id",
                "dataset_id",
                "sample_id",
                "program_id",
            ],
            "labels_used_only_as_aggregated_internal_probe_statistics": True,
        },
        "fit_audit": fit_audit,
        "discovery": [episode.to_dict() for episode in discovery],
        "evaluation": evaluation,
        "counts": {
            "discovery_episodes": len(discovery),
            "evaluation_episodes": len(config.evaluation_seeds) * len(Capability),
            "condition_cells": len(evaluation),
        },
        "evidence_scope": {
            "confirmatory": False,
            "external_suite": False,
            "test_or_validation_accessed": False,
            "causal_claims_allowed": False,
            "superiority_claims_allowed": False,
            "known_skill_selection_only": True,
            "free_program_generation": False,
        },
    }
    payload["payload_sha256"] = canonical_sha256(payload)
    return payload, controller.checkpoint()


def _run_episode(
    seed: int,
    capability: Capability,
    config: Galaxy0Config,
    device: torch.device,
) -> EpisodeTrials:
    capability_index = tuple(Capability).index(capability)
    generation_seed = seed * 100 + capability_index
    datasets = {
        split: CapabilityDataset(
            split,
            generation_seed=generation_seed,
            pairs_per_capability=config.pairs_per_split,
            capabilities=(capability,),
        )
        for split in (
            DiscoverySplit.TRAIN,
            DiscoverySplit.INNER_PROBE,
            DiscoverySplit.ACQUISITION_REPORT,
            DiscoverySplit.FROZEN_INFERENCE,
        )
    }
    signature = visible_probe_signature(datasets[DiscoverySplit.INNER_PROBE])
    layout = probe_layout(datasets[DiscoverySplit.TRAIN])
    schedule = paired_batch_schedule(
        datasets[DiscoverySplit.TRAIN],
        updates=config.updates,
        batch_size=config.batch_size,
        seed=seed * 10_000 + capability_index * 101 + 17,
    )
    trials: dict[ActionKind, TrialResult] = {}
    for action in legal_actions(layout):
        trials[action] = run_trial(
            action,
            datasets[DiscoverySplit.TRAIN],
            datasets[DiscoverySplit.ACQUISITION_REPORT],
            datasets[DiscoverySplit.FROZEN_INFERENCE],
            schedule,
            model_seed=seed * 1_000 + capability_index,
            device=device,
            config=config,
        )
    return EpisodeTrials(
        seed=seed,
        capability=capability,
        layout=layout,
        signature=signature,
        arena_hashes={split.value: dataset.dataset_hash for split, dataset in datasets.items()},
        trials=trials,
    )


def _evaluate_conditions(
    episode: EpisodeTrials,
    controller: SupportAwareController,
    config: Galaxy0Config,
) -> list[dict[str, object]]:
    legal = tuple(episode.trials)
    oracle = max(legal, key=lambda action: episode.trials[action].utility)
    random_generator = random.Random(episode.seed * 97 + tuple(Capability).index(episode.capability))
    fixed = {
        PrimitiveLayout.SET: ActionKind.GLOBAL_ATTENTION,
        PrimitiveLayout.SEQUENCE: ActionKind.CAUSAL_ATTENTION,
        PrimitiveLayout.GRID: ActionKind.GRID_CONV2D,
    }[episode.layout]
    if fixed not in legal:
        fixed = ActionKind.NOOP
    learned = controller.select(episode.signature, legal)
    selections: dict[SelectionCondition, tuple[ActionKind, ControllerDecision | None]] = {
        SelectionCondition.NOOP: (ActionKind.NOOP, None),
        SelectionCondition.RANDOM_SAFE: (random_generator.choice(legal), None),
        SelectionCondition.FIXED_LAYOUT: (fixed, None),
        SelectionCondition.SUPPORT_RANKER: (learned.action, learned),
        SelectionCondition.ORACLE_DIAGNOSTIC: (oracle, None),
    }
    rows: list[dict[str, object]] = []
    noop = episode.trials[ActionKind.NOOP]
    oracle_utility = episode.trials[oracle].utility
    for condition, (selected, decision) in selections.items():
        receipt = validate_transaction(selected, episode.trials, config)
        deployed = episode.trials[receipt.deployed_action]
        row: dict[str, object] = {
            "schema": "phase5-galaxy0-evaluation-cell-v1",
            "seed": episode.seed,
            "capability": episode.capability.value,
            "layout": episode.layout.name,
            "condition": condition.value,
            "signature_sha256": canonical_sha256(episode.signature.to_dict()),
            "selected_action": selected.value,
            "oracle_action": oracle.value,
            "selection_correct": selected is oracle,
            "selection_regret": oracle_utility - episode.trials[selected].utility,
            "transaction": receipt.to_dict(),
            "deployed": deployed.to_dict(),
            "noop": noop.to_dict(),
            "deployed_utility_advantage": deployed.utility - noop.utility,
            "deployed_frozen_advantage": deployed.frozen_accuracy - noop.frozen_accuracy,
            "ood": bool(decision.ood) if decision is not None else False,
            "fallback": bool(decision.fallback) if decision is not None else False,
            "controller_decision": decision.to_dict() if decision is not None else None,
        }
        row["cell_sha256"] = canonical_sha256(row)
        rows.append(row)
    return rows


def load_config(path: Path) -> Galaxy0Config:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("GALAXY.0 config must be a JSON object")
    payload = cast(dict[str, Any], raw)
    payload["discovery_seeds"] = tuple(payload["discovery_seeds"])
    payload["evaluation_seeds"] = tuple(payload["evaluation_seeds"])
    config = Galaxy0Config(**payload)
    if canonical_sha256(raw) != config.sha256():
        raise ValueError("config JSON is not the canonical Galaxy0Config payload")
    return config


def write_campaign(
    output_root: Path,
    config: Galaxy0Config,
    *,
    device: torch.device,
) -> dict[str, object]:
    output_root.mkdir(parents=True, exist_ok=True)
    run_path = output_root / "campaign.json"
    checkpoint_path = output_root / "controller.pt"
    if run_path.exists() or checkpoint_path.exists():
        raise FileExistsError("refusing to overwrite an existing GALAXY.0 campaign")
    payload, checkpoint = run_campaign(config, device=device)
    _write_json_atomic(run_path, payload)
    temporary = checkpoint_path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, checkpoint_path)
    sidecar = {
        "schema": "phase5-galaxy0-controller-sidecar-v1",
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "campaign_sha256": sha256_file(run_path),
        "config_sha256": config.sha256(),
    }
    _write_json_atomic(output_root / "controller.sidecar.json", sidecar)
    return payload


def _write_json_atomic(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    temporary.write_text(data, encoding="utf-8")
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_tree_sha256() -> str:
    source = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(source.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def upstream_provenance() -> dict[str, object]:
    workspace = Path(__file__).resolve().parents[4]
    relative = (
        "phase5_sol/src/neurodev_phase5sol/primitives.py",
        "phase5_sol_1/src/neurodev_phase5sol1/arena.py",
        "phase5_sol_1/src/neurodev_phase5sol1/contracts.py",
        "phase5_sol_1/src/neurodev_phase5sol1/dna.py",
        "phase5_sol_1/src/neurodev_phase5sol1/genome.py",
        "phase5_sol_1/src/neurodev_phase5sol1/phenotype.py",
        "phase5_sol_1/src/neurodev_phase5sol1/skill_library.py",
    )
    files = {name: sha256_file(workspace / name) for name in relative}
    return {
        "schema": "phase5-galaxy0-upstream-provenance-v1",
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
        "upstream_mutated": False,
    }


def _set_seed(seed: int) -> None:
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

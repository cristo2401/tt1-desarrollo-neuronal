"""Campaña reanudable: preregistro, piloto, descubrimiento y evaluación."""

from __future__ import annotations

import gc
import json
import math
import platform
import random
import socket
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase45.evaluation import nearest_static_width
from neurodev_phase45.genomes import SourceGenomes
from omegaconf import OmegaConf

from neurodev_phase46.controller import (
    ActionRidgeModel,
    LearnedUtilityPolicy,
    RandomSafePolicy,
    RewardRecord,
    StructuralAction,
)
from neurodev_phase46.data import TaskData, load_fashion, load_multidomain
from neurodev_phase46.discovery import coverage, fit_controller, grouped_diagnostics
from neurodev_phase46.evaluation import (
    make_scenario,
    resolved_lifetime_config,
    run_heuristic_lifetime,
    run_policy_lifetime,
)
from neurodev_phase46.genomes import load_sources
from neurodev_phase46.io import (
    append_jsonl,
    canonical_sha256,
    read_json,
    read_jsonl,
    sha256_file,
    tree_sha256,
    write_json,
)
from neurodev_phase46.pruning_probe import run_probe


class ScriptedSafePolicy:
    """Política de piloto: solicita acciones sólo cuando la máscara las permite."""

    def __init__(self, script: tuple[StructuralAction, ...]) -> None:
        self.script = script
        self.position = 0
        self.transitions: list[dict[str, Any]] = []

    @property
    def last_propensity(self) -> float:
        return 1.0

    def select(
        self,
        context: tuple[float, ...],
        valid_actions: tuple[StructuralAction, ...],
    ) -> StructuralAction:
        del context
        if self.position >= len(self.script):
            return StructuralAction.NOOP
        requested = self.script[self.position]
        if requested in valid_actions:
            self.position += 1
            return requested
        return StructuralAction.NOOP

    def observe(
        self,
        context: tuple[float, ...],
        action: StructuralAction,
        reward: float | RewardRecord,
    ) -> None:
        total = reward.total if isinstance(reward, RewardRecord) else float(reward)
        self.transitions.append(
            {"context": list(context), "action": action.value, "reward": total}
        )


class Phase46Campaign:
    def __init__(
        self,
        project: Path,
        config_path: Path,
        device: torch.device,
    ) -> None:
        self.project = project.resolve()
        self.config_path = config_path.resolve()
        self.config = cast(
            dict[str, Any],
            OmegaConf.to_container(OmegaConf.load(self.config_path), resolve=True),
        )
        self.device = device
        self.phase4_root = (
            self.project / str(self.config["provenance"]["phase4_root"])
        ).resolve()
        self.phase4_config_path = (
            self.project / str(self.config["provenance"]["phase4_config"])
        ).resolve()
        self.phase4_config = cast(
            dict[str, Any],
            OmegaConf.to_container(OmegaConf.load(self.phase4_config_path), resolve=True),
        )
        self.lifetime_config = resolved_lifetime_config(self.phase4_config, self.config)
        self.campaigns = (
            self.project / str(self.config["provenance"]["phase4_campaigns"])
        ).resolve()
        self.multidomain_root = (
            self.project / str(self.config["provenance"]["multidomain_root"])
        ).resolve()
        self.artifacts = self.project / "artifacts"
        self._data_cache: dict[str, TaskData] = {}
        self._sources: dict[int, SourceGenomes] | None = None

    def preregister(self) -> dict[str, Any]:
        path = self.artifacts / "preregistration_freeze.json"
        if path.exists():
            existing = read_json(path)
            self.verify_preregistration(existing)
            return existing
        tracked = self._tracked_phase46_files()
        inputs = self._input_hashes()
        payload: dict[str, Any] = {
            "schema_version": "4.6.0",
            "status": "PREREGISTERED_FROZEN_NOT_RUN",
            "created_at_unix": time.time(),
            "config_sha256": sha256_file(self.config_path),
            "protocol_sha256": sha256_file(self.project / "docs" / "PROTOCOL.md"),
            "phase46_tree_sha256": tree_sha256(self.project, tracked),
            "tracked_files": [str(path.relative_to(self.project)) for path in tracked],
            "input_hashes": inputs,
            "official_test_used": False,
            "validation_used": False,
        }
        payload["freeze_sha256"] = canonical_sha256(payload)
        write_json(path, payload)
        return payload

    def verify_preregistration(self, payload: dict[str, Any] | None = None) -> None:
        frozen = payload or read_json(self.artifacts / "preregistration_freeze.json")
        expected = str(frozen["freeze_sha256"])
        without_hash = {key: value for key, value in frozen.items() if key != "freeze_sha256"}
        if canonical_sha256(without_hash) != expected:
            raise RuntimeError("Phase 4.6 preregistration freeze content changed")
        if sha256_file(self.config_path) != str(frozen["config_sha256"]):
            raise RuntimeError("Phase 4.6 config changed after preregistration")
        tracked = [self.project / str(item) for item in frozen["tracked_files"]]
        if tree_sha256(self.project, tracked) != str(frozen["phase46_tree_sha256"]):
            raise RuntimeError("Phase 4.6 code/protocol changed after preregistration")
        if self._input_hashes() != frozen["input_hashes"]:
            raise RuntimeError("a frozen Phase 4/4.5/data input changed")

    def run_pilot(self) -> dict[str, Any]:
        self.verify_preregistration()
        output = self.artifacts / f"pilot_{int(self.config['pilot_seed'])}"
        summary_path = output / "summary.json"
        if summary_path.exists():
            return read_json(summary_path)
        pilot_config = cast(dict[str, Any], json.loads(json.dumps(self.lifetime_config)))
        pilot_config["training"]["steps_per_task"] = 90
        pilot_config["training"]["probe_size"] = 128
        pilot_config["structure"]["minimum_prune_age"] = 30
        pilot_config["structure"]["widen_before_add_block"] = 1
        source = self.sources()[int(self.config["source_seeds"][0])]
        family = "fashion_evo"
        spec = self.family_spec(family)
        data = self.data(family)
        seed = int(self.config["pilot_seed"])
        scenario = make_scenario(seed, family, TaskPartition.EVO)
        cases = (
            (
                "ordinary_script",
                "ordinary",
                ScriptedSafePolicy(
                    (
                        StructuralAction.WIDEN,
                        StructuralAction.ADD_BLOCK,
                        StructuralAction.NOOP,
                    )
                ),
            ),
            (
                "dormant_prune",
                "dormant",
                ScriptedSafePolicy((StructuralAction.PRUNE,)),
            ),
            (
                "active_veto",
                "active_control",
                ScriptedSafePolicy((StructuralAction.PRUNE,)),
            ),
        )
        rows: list[dict[str, Any]] = []
        for case, intervention, policy in cases:
            payload = run_policy_lifetime(
                genome=source.neutral,
                data=data,
                config=pilot_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=int(self.config["model"]["initial_width"]),
                policy=policy,
                intervention=intervention,
            )
            row = {"case": case, **payload}
            rows.append(row)
            append_jsonl(output / "lives.jsonl", row)
            gc.collect()
            self._empty_cache()
        actions = [
            event["action"]
            for row in rows
            for event in cast(list[dict[str, Any]], row["detail"]["action_events"])
        ]
        summary = {
            "schema_version": "4.6.0",
            "status": "PILOT_PASSED",
            "cases": len(rows),
            "finite": all(_finite_metrics(row) for row in rows),
            "all_feasible": all(bool(row["metrics"]["feasible"]) for row in rows),
            "observed_actions": sorted(set(actions)),
            "all_action_schemas_serializable": True,
            "official_test_used": False,
            "validation_used": False,
            "peak_vram_bytes": max(int(row["detail"]["peak_vram_bytes"]) for row in rows),
        }
        required = {action.value for action in StructuralAction}
        if not summary["finite"] or not required.issubset(actions):
            summary["status"] = "PILOT_FAILED"
        write_json(summary_path, summary)
        return summary

    def run_discovery(self) -> dict[str, Any]:
        self.verify_preregistration()
        pilot = read_json(
            self.artifacts / f"pilot_{int(self.config['pilot_seed'])}" / "summary.json"
        )
        if pilot["status"] != "PILOT_PASSED":
            raise RuntimeError("canonical discovery requires a passed technical pilot")
        output = self.artifacts / "discovery"
        lives_path = output / "lives.jsonl"
        transitions_path = output / "transitions.jsonl"
        completed = {str(row["life_key"]) for row in read_jsonl(lives_path)}
        discovery = cast(dict[str, Any], self.config["discovery"])
        all_seeds = [
            *[int(item) for item in discovery["primary_seeds"]],
            *[int(item) for item in discovery["reserve_seeds"]],
        ]
        source_seed = int(self.config["source_seeds"][0])
        source = self.sources()[source_seed]
        consumed: list[int] = sorted(
            {int(row["discovery_seed"]) for row in read_jsonl(lives_path)}
        )
        for seed in all_seeds:
            for family in discovery["families"]:
                family = str(family)
                life_key = f"DISCOVERY:{family}:{source_seed}:{seed}"
                if life_key in completed:
                    continue
                spec = self.family_spec(family)
                scenario = make_scenario(seed, family, self.partition(family))
                intervention = self._discovery_intervention(seed, family)
                policy = RandomSafePolicy(
                    scenario.streams.structure,
                    cast(Mapping[str, float], self.config["controller"]["random_weights"]),
                )
                payload = run_policy_lifetime(
                    genome=source.neutral,
                    data=self.data(family),
                    config=self.lifetime_config,
                    device=self.device,
                    scenario=scenario,
                    family=family,
                    input_features=int(spec["input_features"]),
                    classes=int(spec["classes"]),
                    initial_width=int(self.config["model"]["initial_width"]),
                    policy=policy,
                    intervention=intervention,
                )
                row = {
                    "life_key": life_key,
                    "experiment": "RANDOM_SAFE_DISCOVERY",
                    "source_seed": source_seed,
                    "discovery_seed": seed,
                    **payload,
                }
                events = cast(list[dict[str, Any]], payload["detail"]["action_events"])
                records = policy.records
                if len(events) != len(records):
                    raise RuntimeError("one delayed reward is required for every discovery action")
                for index, (event, record) in enumerate(zip(events, records, strict=True)):
                    transition = {
                        "schema_version": "4.6.0",
                        "transition_key": f"{life_key}:{index:03d}",
                        "life_key": life_key,
                        "family": family,
                        "source_seed": source_seed,
                        "discovery_seed": seed,
                        "intervention": intervention,
                        "decision_step": int(event["step"]),
                        "valid_actions": event["valid_actions"],
                        "committed": bool(event["outcome"]["committed"]),
                        "invalid": bool(event["outcome"]["invalid"]),
                        **record.to_dict(),
                    }
                    append_jsonl(transitions_path, transition)
                append_jsonl(lives_path, row)
                completed.add(life_key)
                gc.collect()
                self._empty_cache()
            if seed not in consumed:
                consumed.append(seed)
            current = coverage(read_jsonl(transitions_path), discovery)
            primary = seed in {int(item) for item in discovery["primary_seeds"]}
            if current["passed"] and (
                not primary or bool(discovery["stop_when_coverage_reached"])
            ):
                break
        rows = read_jsonl(transitions_path)
        final_coverage = coverage(rows, discovery)
        summary: dict[str, Any] = {
            "schema_version": "4.6.0",
            "status": (
                "DISCOVERY_READY_TO_FREEZE"
                if final_coverage["passed"]
                else "DISCOVERY_INSUFFICIENT"
            ),
            "consumed_seeds": consumed,
            "lives": len(read_jsonl(lives_path)),
            "coverage": final_coverage,
            "official_test_used": False,
            "validation_used": False,
        }
        write_json(output / "summary.json", summary)
        if final_coverage["passed"]:
            freeze = self._fit_and_freeze_controller(rows, consumed)
            summary["status"] = "DISCOVERY_FROZEN"
            summary["controller_freeze_sha256"] = freeze["freeze_sha256"]
            write_json(output / "summary.json", summary)
        return summary

    def run_evaluation_shard(self, shard_index: int, shard_count: int) -> dict[str, Any]:
        if not 0 <= shard_index < shard_count:
            raise ValueError("shard index must be in [0, shard_count)")
        model, controller_freeze = self._load_frozen_controller()
        output = self.artifacts / "canonical" / "shards"
        path = output / f"lives_shard_{shard_index:02d}.jsonl"
        completed = {str(row["record_key"]) for row in read_jsonl(path)}
        evaluation = cast(dict[str, Any], self.config["evaluation"])
        cells = [
            (str(family), int(source_seed), int(evaluation_seed))
            for family in evaluation["families"]
            for source_seed in self.config["source_seeds"]
            for evaluation_seed in evaluation["evaluation_seeds"]
        ]
        assigned = [cell for index, cell in enumerate(cells) if index % shard_count == shard_index]
        for family, source_seed, evaluation_seed in assigned:
            source = self.sources()[source_seed]
            spec = self.family_spec(family)
            scenario = make_scenario(evaluation_seed, family, self.partition(family))
            learned = self._evaluation_life(
                condition="LEARNED_SAFE",
                source=source,
                source_seed=source_seed,
                evaluation_seed=evaluation_seed,
                family=family,
                spec=spec,
                scenario=scenario,
                model=model,
                controller_freeze=controller_freeze,
                completed=completed,
                path=path,
            )
            target = int(learned["detail"]["parameters_final"])
            for condition in evaluation["conditions"]:
                condition = str(condition)
                if condition == "LEARNED_SAFE":
                    continue
                self._evaluation_life(
                    condition=condition,
                    source=source,
                    source_seed=source_seed,
                    evaluation_seed=evaluation_seed,
                    family=family,
                    spec=spec,
                    scenario=scenario,
                    model=model,
                    controller_freeze=controller_freeze,
                    completed=completed,
                    path=path,
                    static_target=target,
                )
            gc.collect()
            self._empty_cache()
        rows = read_jsonl(path)
        summary = {
            "schema_version": "4.6.0",
            "status": "SHARD_COMPLETED",
            "shard_index": shard_index,
            "shard_count": shard_count,
            "assigned_cells": len(assigned),
            "lives": len(rows),
            "records_sha256": canonical_sha256(rows),
            "controller_freeze_sha256": controller_freeze["freeze_sha256"],
        }
        write_json(output / f"summary_shard_{shard_index:02d}.json", summary)
        return summary

    def merge_evaluation(self, shard_count: int) -> dict[str, Any]:
        _, controller_freeze = self._load_frozen_controller()
        canonical = self.artifacts / "canonical"
        merged_path = canonical / "lives.jsonl"
        if merged_path.exists():
            raise RuntimeError("canonical merge already exists; refusing to overwrite")
        rows: list[dict[str, Any]] = []
        for index in range(shard_count):
            summary = read_json(canonical / "shards" / f"summary_shard_{index:02d}.json")
            if summary["status"] != "SHARD_COMPLETED":
                raise RuntimeError(f"evaluation shard {index} is incomplete")
            shard_rows = read_jsonl(
                canonical / "shards" / f"lives_shard_{index:02d}.jsonl"
            )
            if canonical_sha256(shard_rows) != summary["records_sha256"]:
                raise RuntimeError(f"evaluation shard {index} hash mismatch")
            rows.extend(shard_rows)
        rows.sort(key=lambda row: str(row["record_key"]))
        keys = [str(row["record_key"]) for row in rows]
        if len(keys) != len(set(keys)):
            raise RuntimeError("duplicate canonical evaluation record")
        expected = (
            len(self.config["evaluation"]["families"])
            * len(self.config["source_seeds"])
            * len(self.config["evaluation"]["evaluation_seeds"])
            * len(self.config["evaluation"]["conditions"])
        )
        if len(rows) != expected:
            raise RuntimeError(f"expected {expected} lives, found {len(rows)}")
        merged_path.parent.mkdir(parents=True, exist_ok=True)
        for row in rows:
            append_jsonl(merged_path, row)
        manifest = {
            "schema_version": "4.6.0",
            "status": "EVALUATION_COMPLETED",
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(self.device),
            "shards": shard_count,
            "lives": len(rows),
            "records_sha256": canonical_sha256(rows),
            "controller_freeze_sha256": controller_freeze["freeze_sha256"],
            "official_test_used": False,
            "validation_used": False,
        }
        write_json(canonical / "manifest.json", manifest)
        return manifest

    def run_pruning_probe(self) -> dict[str, Any]:
        model, controller_freeze = self._load_frozen_controller()
        canonical = self.artifacts / "canonical"
        if not (canonical / "manifest.json").exists():
            raise RuntimeError("pruning probe requires the completed frozen evaluation")
        path = canonical / "pruning_probe.json"
        if path.exists():
            return read_json(path)
        family = "fashion_meta"
        spec = self.family_spec(family)
        probe = cast(dict[str, Any], self.config["pruning_probe"])
        source_seed = int(self.config["source_seeds"][0])
        before = canonical_sha256(model.to_dict())
        rows = run_probe(
            model=model,
            genome=self.sources()[source_seed].neutral,
            data=self.data(family),
            config=self.config,
            device=self.device,
            family=family,
            classes=int(spec["classes"]),
            input_features=int(spec["input_features"]),
            seeds=[int(item) for item in probe["seeds"]],
            widths=[int(item) for item in probe["widths"]],
        )
        after = canonical_sha256(model.to_dict())
        if before != after:
            raise RuntimeError("pruning probe changed the frozen controller")
        payload = {
            "schema_version": "4.6.0",
            "status": "COMPLETED",
            "controller_freeze_sha256": controller_freeze["freeze_sha256"],
            "controller_updated": False,
            "rows": rows,
            "rows_sha256": canonical_sha256(rows),
        }
        write_json(path, payload)
        return payload

    def family_spec(self, family: str) -> dict[str, Any]:
        return cast(dict[str, Any], self.config["families"][family])

    def partition(self, family: str) -> TaskPartition:
        return TaskPartition.META if family == "fashion_meta" else TaskPartition.EVO

    def data(self, family: str) -> TaskData:
        if family not in self._data_cache:
            if family.startswith("fashion_"):
                self._data_cache[family] = load_fashion(
                    self.phase4_root, self.phase4_config
                )
            else:
                spec = self.family_spec(family)
                self._data_cache[family] = load_multidomain(
                    self.multidomain_root,
                    family,
                    int(spec["task_groups"]),
                )
        return self._data_cache[family]

    def sources(self) -> dict[int, SourceGenomes]:
        if self._sources is None:
            self._sources = load_sources(
                self.campaigns, [int(item) for item in self.config["source_seeds"]]
            )
        return self._sources

    def _fit_and_freeze_controller(
        self, rows: list[dict[str, Any]], consumed: list[int]
    ) -> dict[str, Any]:
        output = self.artifacts / "discovery"
        controller_config = cast(dict[str, Any], self.config["controller"])
        model = fit_controller(rows, controller_config)
        write_json(output / "controller.json", model.to_dict())
        diagnostic = grouped_diagnostics(
            rows,
            controller_config,
            int(self.config["discovery"]["grouped_diagnostic_folds"]),
        )
        write_json(output / "grouped_diagnostics.json", diagnostic)
        payload: dict[str, Any] = {
            "schema_version": "4.6.0",
            "status": "CONTROLLER_FROZEN",
            "created_at_unix": time.time(),
            "controller_sha256": sha256_file(output / "controller.json"),
            "transitions_sha256": sha256_file(output / "transitions.jsonl"),
            "grouped_diagnostics_sha256": sha256_file(
                output / "grouped_diagnostics.json"
            ),
            "preregistration_freeze_sha256": read_json(
                self.artifacts / "preregistration_freeze.json"
            )["freeze_sha256"],
            "consumed_seeds": consumed,
            "coverage": coverage(rows, self.config["discovery"]),
            "controller_state_sha256": canonical_sha256(model.to_dict()),
            "allow_updates_after_freeze": False,
            "official_test_used": False,
            "validation_used": False,
        }
        payload["freeze_sha256"] = canonical_sha256(payload)
        write_json(output / "controller_freeze.json", payload)
        return payload

    def _load_frozen_controller(self) -> tuple[ActionRidgeModel, dict[str, Any]]:
        self.verify_preregistration()
        output = self.artifacts / "discovery"
        frozen = read_json(output / "controller_freeze.json")
        expected = str(frozen["freeze_sha256"])
        without_hash = {key: value for key, value in frozen.items() if key != "freeze_sha256"}
        if canonical_sha256(without_hash) != expected:
            raise RuntimeError("controller freeze content changed")
        if sha256_file(output / "controller.json") != frozen["controller_sha256"]:
            raise RuntimeError("frozen controller hash mismatch")
        if sha256_file(output / "transitions.jsonl") != frozen["transitions_sha256"]:
            raise RuntimeError("frozen discovery transitions hash mismatch")
        model = ActionRidgeModel.from_dict(read_json(output / "controller.json"))
        if canonical_sha256(model.to_dict()) != frozen["controller_state_sha256"]:
            raise RuntimeError("frozen controller state mismatch")
        return model, frozen

    def _evaluation_life(
        self,
        *,
        condition: str,
        source: SourceGenomes,
        source_seed: int,
        evaluation_seed: int,
        family: str,
        spec: dict[str, Any],
        scenario: Any,
        model: ActionRidgeModel,
        controller_freeze: dict[str, Any],
        completed: set[str],
        path: Path,
        static_target: int | None = None,
    ) -> dict[str, Any]:
        record_key = f"EVALUATION:{family}:{source_seed}:{evaluation_seed}:{condition}"
        if record_key in completed:
            existing = next(row for row in read_jsonl(path) if row["record_key"] == record_key)
            return existing
        data = self.data(family)
        initial_width = int(self.config["model"]["initial_width"])
        policy_audit: dict[str, Any] | None = None
        controller_before = canonical_sha256(model.to_dict())
        if condition in {"LEARNED_SAFE", "LEARNED_SAFE_G20_LEARN"}:
            learned_policy = LearnedUtilityPolicy(
                model,
                margin=float(self.config["controller"]["margin"]),
                min_samples_per_action=1,
                feature_clip_z=float(self.config["controller"]["feature_clip_z"]),
            )
            genome = (
                source.neutral
                if condition == "LEARNED_SAFE"
                else source.dev_neutral_learn_g20
            )
            payload = run_policy_lifetime(
                genome=genome,
                data=data,
                config=self.lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=learned_policy,
            )
            policy_audit = {
                "policy": "LEARNED_UTILITY_FROZEN",
                "observations_recorded_without_refit": len(learned_policy.records),
                "ood_count": learned_policy.ood_count,
                "last_audit_reason": learned_policy.last_audit_reason,
            }
        elif condition == "RANDOM_SAFE":
            random_policy = RandomSafePolicy(
                scenario.streams.structure,
                cast(Mapping[str, float], self.config["controller"]["random_weights"]),
            )
            payload = run_policy_lifetime(
                genome=source.neutral,
                data=data,
                config=self.lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=random_policy,
            )
            policy_audit = {
                "policy": "RANDOM_SAFE_FROZEN_WEIGHTS",
                "observations_recorded_without_refit": len(random_policy.records),
            }
        else:
            mapping: dict[str, tuple[TypedGenome, bool]] = {
                "HEURISTIC_G20_DEV": (source.dev_g20_learn_neutral, True),
                "HEURISTIC_NEUTRAL": (source.neutral, True),
                "NO_GROWTH": (source.neutral, False),
                "G20_LEARN_ONLY": (source.dev_neutral_learn_g20, False),
                "STATIC_MATCHED": (source.neutral, False),
            }
            if condition not in mapping:
                raise ValueError(f"unknown Phase 4.6 evaluation condition {condition!r}")
            genome, growth = mapping[condition]
            if condition == "STATIC_MATCHED":
                if static_target is None:
                    raise RuntimeError("STATIC_MATCHED requires the learned paired target")
                initial_width = nearest_static_width(
                    int(spec["input_features"]), int(spec["classes"]), static_target
                )
            payload = run_heuristic_lifetime(
                genome=genome,
                data=data,
                config=self.lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                allow_growth=growth,
            )
        controller_after = canonical_sha256(model.to_dict())
        if controller_after != controller_before:
            raise RuntimeError("frozen controller changed during evaluation")
        row = {
            "schema_version": "4.6.0",
            "record_key": record_key,
            "experiment": "FROZEN_CONTROLLER_EVALUATION",
            "condition": condition,
            "source_seed": source_seed,
            "evaluation_seed": evaluation_seed,
            "controller_freeze_sha256": controller_freeze["freeze_sha256"],
            "controller_state_before": controller_before,
            "controller_state_after": controller_after,
            "controller_updated": False,
            "policy_audit": policy_audit,
            **payload,
        }
        if condition == "STATIC_MATCHED":
            if static_target is None:
                raise RuntimeError("STATIC_MATCHED lost its paired target")
            row["matched_target_parameters"] = static_target
            row["matched_parameter_error"] = (
                int(payload["detail"]["parameters_final"]) - static_target
            )
        append_jsonl(path, row)
        completed.add(record_key)
        return row

    def _discovery_intervention(self, seed: int, family: str) -> str:
        randomizer = random.Random(f"p46-intervention:{seed}:{family}")
        draw = randomizer.random()
        dormant = float(self.config["discovery"]["dormant_branch_injection_probability"])
        active = float(self.config["discovery"]["active_branch_control_probability"])
        if draw < dormant:
            return "dormant"
        if draw < dormant + active:
            return "active_control"
        return "ordinary"

    def _tracked_phase46_files(self) -> list[Path]:
        candidates = [
            self.config_path,
            self.project / "docs" / "PROTOCOL.md",
            self.project / "README.md",
            self.project / "pyproject.toml",
            *sorted((self.project / "src").rglob("*.py")),
            *sorted((self.project / "tests").rglob("*.py")),
            *sorted((self.project / "scripts").rglob("*.sh")),
        ]
        return sorted({path.resolve() for path in candidates})

    def _input_hashes(self) -> dict[str, str]:
        paths = {
            "phase4_freeze": (
                self.project / str(self.config["provenance"]["phase4_freeze"])
            ).resolve(),
            "phase45_freeze": (
                self.project / str(self.config["provenance"]["phase45_freeze"])
            ).resolve(),
            "phase45_aggregate": (
                self.project / str(self.config["provenance"]["phase45_aggregate"])
            ).resolve(),
            "fashion_split": (
                self.project / str(self.config["provenance"]["fashion_split_manifest"])
            ).resolve(),
            "phase4_config": self.phase4_config_path,
        }
        for family in ("text20", "har", "k49lt", "cifar100"):
            paths[f"{family}_manifest"] = self.multidomain_root / family / "manifest.json"
        for seed in self.config["source_seeds"]:
            seed = int(seed)
            paths[f"source_joint_g0_seed{seed}"] = (
                self.campaigns / f"EVOLVED_JOINT_seed{seed}" / "generation_000.json"
            )
            paths[f"source_joint_g20_seed{seed}"] = (
                self.campaigns / f"EVOLVED_JOINT_seed{seed}" / "generation_020.json"
            )
            paths[f"source_random_g20_seed{seed}"] = (
                self.campaigns / f"RANDOM_GENOME_SEARCH_seed{seed}" / "generation_020.json"
            )
        return {key: sha256_file(path) for key, path in paths.items()}

    def _empty_cache(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def load_campaign(
    project: Path,
    config_path: Path | None = None,
    device_name: str | None = None,
) -> Phase46Campaign:
    config_path = config_path or project / "configs" / "canonical.yaml"
    raw = cast(
        dict[str, Any],
        OmegaConf.to_container(OmegaConf.load(config_path), resolve=True),
    )
    requested = device_name or str(raw["runtime"]["requested_device"])
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Phase 4.6 requested CUDA but it is unavailable")
    device = torch.device(requested)
    threads = int(raw["runtime"]["cpu_threads_per_worker"])
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(bool(raw["runtime"]["deterministic"]), warn_only=False)
    return Phase46Campaign(project, config_path, device)


def _finite_metrics(row: dict[str, Any]) -> bool:
    metrics = row["metrics"]
    return all(
        math.isfinite(float(metrics[key]))
        for key in (
            "performance",
            "adaptation",
            "retention",
            "cost_normalized",
            "scalar_control",
        )
    )

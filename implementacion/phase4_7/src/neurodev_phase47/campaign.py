"""Orquestación reanudable y congelada de la campaña Phase 4.7."""

from __future__ import annotations

import copy
import gc
import math
import platform
import socket
import time
from pathlib import Path
from typing import Any, cast

import joblib  # type: ignore[import-untyped]
import torch
from neurodev_phase2.morphisms.compaction import parameter_count
from neurodev_phase4.evaluation.neural_lifetime import _move_optimizer
from neurodev_phase4.evaluation.task_families import TaskPartition
from neurodev_phase4.genome.birth import BirthSpec, birth_organism
from neurodev_phase45.evaluation import nearest_static_width
from neurodev_phase45.genomes import SourceGenomes
from neurodev_phase46.campaign import ScriptedSafePolicy
from neurodev_phase46.controller import (
    ActionRidgeModel,
    LearnedUtilityPolicy,
    RandomSafePolicy,
    StructuralAction,
)
from neurodev_phase46.data import TaskData, load_fashion, load_multidomain
from neurodev_phase46.evaluation import (
    _inject_branch,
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
from neurodev_phase46.runner import _execute_action
from omegaconf import OmegaConf

from neurodev_phase47.controller import (
    FEATURE_NAMES,
    ActionForestModel,
    AlternatingRandomPolicy,
    ConservativeForestPolicy,
)
from neurodev_phase47.discovery import build_transitions, coverage, grouped_diagnostics
from neurodev_phase47.runtime import _functional_redundancy_proxy, run_policy_lifetime47


class Phase47Campaign:
    def __init__(self, project: Path, config_path: Path, device: torch.device) -> None:
        self.project = project.resolve()
        self.config_path = config_path.resolve()
        self.config = _load_yaml(self.config_path)
        self.device = device
        provenance = self.config["provenance"]
        self.phase4_root = (self.project / str(provenance["phase4_root"])).resolve()
        self.phase4_config_path = (
            self.project / str(provenance["phase4_config"])
        ).resolve()
        self.phase4_config = _load_yaml(self.phase4_config_path)
        self.phase46_root = (self.project / str(provenance["phase46_root"])).resolve()
        self.phase46_config = _load_yaml(self.phase46_root / "configs" / "canonical.yaml")
        self.p47_lifetime_config = self._lifetime_config(self.config)
        self.p46_lifetime_config = resolved_lifetime_config(
            self.phase4_config, self.phase46_config
        )
        self.campaigns = (
            self.project / str(provenance["phase4_campaigns"])
        ).resolve()
        self.multidomain_root = (
            self.project / str(provenance["multidomain_root"])
        ).resolve()
        self.artifacts = self.project / "artifacts"
        self._data: dict[str, TaskData] = {}
        self._sources: dict[int, SourceGenomes] | None = None

    def preregister(self) -> dict[str, Any]:
        path = self.artifacts / "preregistration_freeze.json"
        if path.exists():
            frozen = read_json(path)
            self.verify_preregistration(frozen)
            return frozen
        tracked = self._tracked_files()
        payload: dict[str, Any] = {
            "schema_version": "4.7.0",
            "status": "PREREGISTERED_FROZEN_NOT_RUN",
            "created_at_unix": time.time(),
            "config_sha256": sha256_file(self.config_path),
            "protocol_sha256": sha256_file(self.project / "docs" / "PROTOCOL.md"),
            "phase47_tree_sha256": tree_sha256(self.project, tracked),
            "tracked_files": [str(path.relative_to(self.project)) for path in tracked],
            "input_hashes": self._input_hashes(),
            "official_test_used": False,
            "validation_used": False,
        }
        payload["freeze_sha256"] = canonical_sha256(payload)
        write_json(path, payload)
        return payload

    def verify_preregistration(self, payload: dict[str, Any] | None = None) -> None:
        frozen = payload or read_json(self.artifacts / "preregistration_freeze.json")
        expected = str(frozen["freeze_sha256"])
        content = {key: value for key, value in frozen.items() if key != "freeze_sha256"}
        if canonical_sha256(content) != expected:
            raise RuntimeError("Phase 4.7 preregistration content changed")
        if sha256_file(self.config_path) != frozen["config_sha256"]:
            raise RuntimeError("Phase 4.7 config changed after preregistration")
        tracked = [self.project / str(item) for item in frozen["tracked_files"]]
        if tree_sha256(self.project, tracked) != frozen["phase47_tree_sha256"]:
            raise RuntimeError("Phase 4.7 code/protocol changed after preregistration")
        if self._input_hashes() != frozen["input_hashes"]:
            raise RuntimeError("a frozen Phase 4-4.6 input changed")

    def run_pilot(self) -> dict[str, Any]:
        self.verify_preregistration()
        output = self.artifacts / f"pilot_{int(self.config['pilot_seed'])}"
        summary_path = output / "summary.json"
        if summary_path.exists():
            return read_json(summary_path)
        config = copy.deepcopy(self.p47_lifetime_config)
        config["training"]["steps_per_task"] = 120
        config["training"]["probe_size"] = 128
        config["structure"]["minimum_prune_age"] = 30
        source = self.sources()[int(self.config["source_seeds"][0])]
        family = "fashion_evo"
        spec = self.family_spec(family)
        scenario = self.scenario(int(self.config["pilot_seed"]), family)
        cases = (
            (
                "ordinary",
                ScriptedSafePolicy(
                    (StructuralAction.WIDEN, StructuralAction.ADD_BLOCK, StructuralAction.NOOP)
                ),
            ),
            ("dormant", ScriptedSafePolicy((StructuralAction.PRUNE,))),
            ("active_control", ScriptedSafePolicy((StructuralAction.PRUNE,))),
        )
        rows: list[dict[str, Any]] = []
        for intervention, policy in cases:
            payload = run_policy_lifetime47(
                genome=source.neutral,
                data=self.data(family),
                config=config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=int(self.config["model"]["initial_width"]),
                policy=policy,
                intervention=intervention,
            )
            row = {"intervention": intervention, **payload}
            rows.append(row)
            append_jsonl(output / "lives.jsonl", row)
        redundancies = [
            float(event["context"]["redundancy"])
            for row in rows
            for event in row["detail"]["action_events"]
        ]
        actions = {
            str(event["action"])
            for row in rows
            for event in row["detail"]["action_events"]
        }
        summary = {
            "schema_version": "4.7.0",
            "status": "PILOT_PASSED",
            "lives": len(rows),
            "finite": all(_finite(row) for row in rows),
            "all_feasible": all(bool(row["metrics"]["feasible"]) for row in rows),
            "observed_actions": sorted(actions),
            "redundancy_range": [min(redundancies), max(redundancies)],
            "peak_vram_bytes": max(int(row["detail"]["peak_vram_bytes"]) for row in rows),
            "official_test_used": False,
            "validation_used": False,
        }
        if not summary["finite"] or not {action.value for action in StructuralAction}.issubset(
            actions
        ):
            summary["status"] = "PILOT_FAILED"
        write_json(summary_path, summary)
        return summary

    def run_discovery(self) -> dict[str, Any]:
        self.verify_preregistration()
        pilot = read_json(
            self.artifacts / f"pilot_{int(self.config['pilot_seed'])}" / "summary.json"
        )
        if pilot["status"] != "PILOT_PASSED":
            raise RuntimeError("Phase 4.7 discovery requires a passed pilot")
        output = self.artifacts / "discovery"
        if (output / "controller_freeze.json").exists():
            return read_json(output / "summary.json")
        lives_path = output / "lives.jsonl"
        transitions_path = output / "transitions.jsonl"
        completed = {str(row["life_key"]) for row in read_jsonl(lives_path)}
        discovery = self.config["discovery"]
        seeds = [
            *[int(item) for item in discovery["primary_seeds"]],
            *[int(item) for item in discovery["reserve_seeds"]],
        ]
        source_seed = int(self.config["source_seeds"][0])
        source = self.sources()[source_seed]
        consumed: list[int] = sorted(
            {int(row["discovery_seed"]) for row in read_jsonl(lives_path)}
        )
        for seed in seeds:
            for family in discovery["families"]:
                family = str(family)
                life_key = f"DISCOVERY:{family}:{source_seed}:{seed}"
                if life_key in completed:
                    continue
                spec = self.family_spec(family)
                scenario = self.scenario(seed, family)
                policy = AlternatingRandomPolicy(
                    scenario.streams.structure,
                    self.config["controller"]["random_weights"],
                )
                intervention = self._intervention(seed, family)
                payload = run_policy_lifetime47(
                    genome=source.neutral,
                    data=self.data(family),
                    config=self.p47_lifetime_config,
                    device=self.device,
                    scenario=scenario,
                    family=family,
                    input_features=int(spec["input_features"]),
                    classes=int(spec["classes"]),
                    initial_width=int(self.config["model"]["initial_width"]),
                    policy=policy,
                    intervention=intervention,
                )
                transitions = build_transitions(
                    life_key=life_key,
                    family=family,
                    detail=payload["detail"],
                    roles=policy.selection_roles,
                    input_features=int(spec["input_features"]),
                    classes=int(spec["classes"]),
                    tasks=int(spec["task_groups"]),
                    hard_cap=int(self.config["structure"]["hard_parameter_cap"]),
                    reward_config=self.config["reward"],
                )
                for transition in transitions:
                    append_jsonl(transitions_path, transition)
                row = {
                    "life_key": life_key,
                    "experiment": "P47_RANDOM_RECOVERY_DISCOVERY",
                    "source_seed": source_seed,
                    "discovery_seed": seed,
                    "intervention": intervention,
                    "eligible_transitions": len(transitions),
                    **payload,
                }
                append_jsonl(lives_path, row)
                completed.add(life_key)
                gc.collect()
                self._empty_cache()
            if seed not in consumed:
                consumed.append(seed)
            current = coverage(read_jsonl(transitions_path), discovery)
            if current["passed"] and bool(discovery["stop_when_coverage_reached"]):
                break
        rows = read_jsonl(transitions_path)
        final_coverage = coverage(rows, discovery)
        summary: dict[str, Any] = {
            "schema_version": "4.7.0",
            "status": "DISCOVERY_INSUFFICIENT",
            "consumed_seeds": consumed,
            "lives": len(read_jsonl(lives_path)),
            "coverage": final_coverage,
            "official_test_used": False,
            "validation_used": False,
        }
        if final_coverage["passed"]:
            frozen = self._fit_and_freeze(rows, consumed)
            summary["status"] = "DISCOVERY_FROZEN"
            summary["controller_freeze_sha256"] = frozen["freeze_sha256"]
        write_json(output / "summary.json", summary)
        return summary

    def run_evaluation_shard(self, shard_index: int, shard_count: int) -> dict[str, Any]:
        if not 0 <= shard_index < shard_count:
            raise ValueError("invalid shard index")
        forest, frozen = self._load_forest()
        old_model = ActionRidgeModel.from_dict(
            read_json(self.phase46_root / "artifacts" / "discovery" / "controller.json")
        )
        output = self.artifacts / "canonical" / "shards"
        path = output / f"lives_shard_{shard_index:02d}.jsonl"
        completed = {str(row["record_key"]) for row in read_jsonl(path)}
        evaluation = self.config["evaluation"]
        cells = [
            (str(family), int(source), int(seed))
            for family in evaluation["families"]
            for source in self.config["source_seeds"]
            for seed in evaluation["seeds"]
        ]
        assigned = [cell for index, cell in enumerate(cells) if index % shard_count == shard_index]
        for family, source_seed, seed in assigned:
            source = self.sources()[source_seed]
            spec = self.family_spec(family)
            scenario = self.scenario(seed, family)
            learned = self._evaluation_life(
                condition="LEARNED47_SAFE",
                source=source,
                source_seed=source_seed,
                evaluation_seed=seed,
                family=family,
                spec=spec,
                scenario=scenario,
                forest=forest,
                old_model=old_model,
                frozen=frozen,
                completed=completed,
                path=path,
            )
            target = int(learned["detail"]["parameters_final"])
            for condition in evaluation["conditions"]:
                if condition == "LEARNED47_SAFE":
                    continue
                self._evaluation_life(
                    condition=str(condition),
                    source=source,
                    source_seed=source_seed,
                    evaluation_seed=seed,
                    family=family,
                    spec=spec,
                    scenario=scenario,
                    forest=forest,
                    old_model=old_model,
                    frozen=frozen,
                    completed=completed,
                    path=path,
                    static_target=target,
                )
            gc.collect()
            self._empty_cache()
        rows = read_jsonl(path)
        summary = {
            "schema_version": "4.7.0",
            "status": "SHARD_COMPLETED",
            "shard_index": shard_index,
            "shard_count": shard_count,
            "assigned_cells": len(assigned),
            "lives": len(rows),
            "records_sha256": canonical_sha256(rows),
            "controller_freeze_sha256": frozen["freeze_sha256"],
        }
        write_json(output / f"summary_shard_{shard_index:02d}.json", summary)
        return summary

    def merge(self, shard_count: int) -> dict[str, Any]:
        _, frozen = self._load_forest()
        canonical = self.artifacts / "canonical"
        merged = canonical / "lives.jsonl"
        if merged.exists():
            raise RuntimeError("canonical lives already merged")
        rows: list[dict[str, Any]] = []
        for index in range(shard_count):
            summary = read_json(canonical / "shards" / f"summary_shard_{index:02d}.json")
            part = read_jsonl(canonical / "shards" / f"lives_shard_{index:02d}.jsonl")
            if summary["status"] != "SHARD_COMPLETED" or canonical_sha256(part) != summary[
                "records_sha256"
            ]:
                raise RuntimeError(f"invalid shard {index}")
            rows.extend(part)
        rows.sort(key=lambda row: str(row["record_key"]))
        expected = (
            len(self.config["evaluation"]["families"])
            * len(self.config["source_seeds"])
            * len(self.config["evaluation"]["seeds"])
            * len(self.config["evaluation"]["conditions"])
        )
        if len(rows) != expected or len({row["record_key"] for row in rows}) != expected:
            raise RuntimeError(f"expected {expected} unique evaluation lives")
        for row in rows:
            append_jsonl(merged, row)
        manifest = {
            "schema_version": "4.7.0",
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
            "controller_freeze_sha256": frozen["freeze_sha256"],
            "official_test_used": False,
            "validation_used": False,
        }
        write_json(canonical / "manifest.json", manifest)
        return manifest

    def run_pruning_probe(self) -> dict[str, Any]:
        forest, frozen = self._load_forest()
        canonical = self.artifacts / "canonical"
        path = canonical / "pruning_probe.json"
        if path.exists():
            return read_json(path)
        if not (canonical / "manifest.json").exists():
            raise RuntimeError("pruning probe requires completed evaluation")
        family = "fashion_meta"
        spec = self.family_spec(family)
        data = self.data(family)
        source = self.sources()[int(self.config["source_seeds"][0])]
        rows: list[dict[str, Any]] = []
        structure = self.p47_lifetime_config["structure"]
        maturity = int(structure["minimum_prune_age"])
        for seed in self.config["pruning_probe"]["seeds"]:
            scenario = self.scenario(int(seed), family)
            tasks = data.tasks(scenario.partition, scenario.task_order_seed)
            for width in self.config["pruning_probe"]["widths"]:
                for branch in ("dormant", "active_control"):
                    organism = birth_organism(
                        source.neutral,
                        BirthSpec(
                            birth_id=f"p47-probe-{seed}-{width}-{branch}",
                            birth_seed=scenario.streams.birth,
                            replay_seed=scenario.streams.replay,
                            input_features=int(spec["input_features"]),
                            hidden_width=int(width),
                            classes=int(spec["classes"]),
                        ),
                    )
                    _inject_branch(organism, branch, scenario.streams.mutation)
                    model = organism.model.to(self.device)
                    _move_optimizer(organism.optimizer, self.device)
                    births = [-100_000]
                    redundancy = _functional_redundancy_proxy(
                        model,
                        tasks[:1],
                        births,
                        maturity,
                        maturity,
                        self.device,
                        int(self.config["training"]["probe_size"]),
                        float(structure["maximum_prune_damage"]),
                    )
                    base = [
                        (minimum + maximum) / 2
                        for minimum, maximum in zip(
                            forest.feature_min[:11], forest.feature_max[:11], strict=True
                        )
                    ]
                    base[5] = parameter_count(model) / int(structure["hard_parameter_cap"])
                    base[7] = redundancy
                    policy = self._forest_policy(forest, spec)
                    action = policy.select(
                        tuple(base), (StructuralAction.NOOP, StructuralAction.PRUNE)
                    )
                    _, _, _, outcome = _execute_action(
                        action,
                        model,
                        organism.optimizer,
                        tasks[0],
                        tasks[:1],
                        births,
                        maturity,
                        structure,
                        self.device,
                        int(self.config["training"]["probe_size"]),
                    )
                    rows.append(
                        {
                            "probe_key": f"{seed}:{width}:{branch}",
                            "seed": int(seed),
                            "width": int(width),
                            "branch_type": branch,
                            "redundancy": redundancy,
                            "parameter_pressure": base[5],
                            "selected_action": action.value,
                            "accepted": outcome.committed
                            and action is StructuralAction.PRUNE,
                            "damage": outcome.damage,
                            "reason": outcome.reason,
                            "ood_count": policy.ood_count,
                            "policy_reasons": policy.reason_counts,
                        }
                    )
        payload = {
            "schema_version": "4.7.0",
            "status": "COMPLETED",
            "controller_freeze_sha256": frozen["freeze_sha256"],
            "controller_updated": False,
            "rows": rows,
            "rows_sha256": canonical_sha256(rows),
        }
        write_json(path, payload)
        return payload

    def data(self, family: str) -> TaskData:
        if family not in self._data:
            if family.startswith("fashion_"):
                self._data[family] = load_fashion(self.phase4_root, self.phase4_config)
            else:
                spec = self.family_spec(family)
                self._data[family] = load_multidomain(
                    self.multidomain_root, family, int(spec["task_groups"])
                )
        return self._data[family]

    def family_spec(self, family: str) -> dict[str, Any]:
        return cast(dict[str, Any], self.config["families"][family])

    def sources(self) -> dict[int, SourceGenomes]:
        if self._sources is None:
            self._sources = load_sources(
                self.campaigns, [int(item) for item in self.config["source_seeds"]]
            )
        return self._sources

    def scenario(self, seed: int, family: str) -> Any:
        partition = TaskPartition.META if family == "fashion_meta" else TaskPartition.EVO
        return make_scenario(seed, f"p47-{family}", partition)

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
        forest: ActionForestModel,
        old_model: ActionRidgeModel,
        frozen: dict[str, Any],
        completed: set[str],
        path: Path,
        static_target: int | None = None,
    ) -> dict[str, Any]:
        key = f"EVALUATION:{family}:{source_seed}:{evaluation_seed}:{condition}"
        if key in completed:
            return next(row for row in read_jsonl(path) if row["record_key"] == key)
        initial_width = int(self.config["model"]["initial_width"])
        policy_audit: dict[str, Any] | None = None
        if condition in {"LEARNED47_SAFE", "LEARNED47_G20_LEARN"}:
            policy = self._forest_policy(forest, spec)
            genome = (
                source.neutral
                if condition == "LEARNED47_SAFE"
                else source.dev_neutral_learn_g20
            )
            payload = run_policy_lifetime47(
                genome=genome,
                data=self.data(family),
                config=self.p47_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=policy,
            )
            policy_audit = {
                "policy": "P47_EXTRA_TREES_LCB_FROZEN",
                "observations_without_refit": policy.observations,
                "ood_count": policy.ood_count,
                "reason_counts": policy.reason_counts,
            }
        elif condition == "LEARNED46_SAFE":
            policy46 = LearnedUtilityPolicy(
                old_model,
                margin=float(self.phase46_config["controller"]["margin"]),
                min_samples_per_action=1,
                feature_clip_z=float(self.phase46_config["controller"]["feature_clip_z"]),
            )
            payload = run_policy_lifetime(
                genome=source.neutral,
                data=self.data(family),
                config=self.p46_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=policy46,
            )
            policy_audit = {
                "policy": "P46_RIDGE_FROZEN",
                "observations_without_refit": len(policy46.records),
                "ood_count": policy46.ood_count,
            }
        elif condition == "RANDOM47_SAFE":
            random_policy = RandomSafePolicy(
                scenario.streams.structure, self.config["controller"]["random_weights"]
            )
            payload = run_policy_lifetime47(
                genome=source.neutral,
                data=self.data(family),
                config=self.p47_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=random_policy,
            )
            policy_audit = {
                "policy": "P47_RANDOM_SAFE",
                "observations_without_refit": len(random_policy.records),
            }
        else:
            mapping = {
                "HEURISTIC_G20_DEV": (source.dev_g20_learn_neutral, True),
                "NO_GROWTH": (source.neutral, False),
                "G20_LEARN_ONLY": (source.dev_neutral_learn_g20, False),
                "STATIC47_MATCHED": (source.neutral, False),
            }
            if condition not in mapping:
                raise ValueError(f"unknown Phase 4.7 condition {condition}")
            genome, growth = mapping[condition]
            if condition == "STATIC47_MATCHED":
                if static_target is None:
                    raise RuntimeError("static match requires paired target")
                initial_width = nearest_static_width(
                    int(spec["input_features"]), int(spec["classes"]), static_target
                )
            payload = run_heuristic_lifetime(
                genome=genome,
                data=self.data(family),
                config=self.p47_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                allow_growth=growth,
            )
        row = {
            "schema_version": "4.7.0",
            "record_key": key,
            "experiment": "P47_FROZEN_EVALUATION",
            "condition": condition,
            "source_seed": source_seed,
            "evaluation_seed": evaluation_seed,
            "controller_freeze_sha256": frozen["freeze_sha256"],
            "controller_updated": False,
            "policy_audit": policy_audit,
            **payload,
        }
        if condition == "STATIC47_MATCHED":
            row["matched_target_parameters"] = static_target
            row["matched_parameter_error"] = int(payload["detail"]["parameters_final"]) - int(
                cast(int, static_target)
            )
        append_jsonl(path, row)
        completed.add(key)
        return row

    def _forest_policy(
        self, forest: ActionForestModel, spec: dict[str, Any]
    ) -> ConservativeForestPolicy:
        config = self.config["controller"]
        return ConservativeForestPolicy(
            forest,
            input_features=int(spec["input_features"]),
            classes=int(spec["classes"]),
            tasks=int(spec["task_groups"]),
            margin=float(config["margin"]),
            uncertainty_beta=float(config["uncertainty_beta"]),
            minimum_samples_per_action=int(config["minimum_samples_per_action"]),
        )

    def _fit_and_freeze(
        self, rows: list[dict[str, Any]], consumed: list[int]
    ) -> dict[str, Any]:
        output = self.artifacts / "discovery"
        forest = ActionForestModel.fit(rows, self.config["controller"])
        joblib.dump(forest, output / "controller.joblib", compress=3)
        write_json(output / "controller_audit.json", forest.audit_dict())
        diagnostics = grouped_diagnostics(
            rows,
            self.config["controller"],
            int(self.config["discovery"]["grouped_folds"]),
        )
        write_json(output / "grouped_diagnostics.json", diagnostics)
        payload: dict[str, Any] = {
            "schema_version": "4.7.0",
            "status": "CONTROLLER_FROZEN",
            "created_at_unix": time.time(),
            "controller_sha256": sha256_file(output / "controller.joblib"),
            "controller_audit_sha256": sha256_file(output / "controller_audit.json"),
            "transitions_sha256": sha256_file(output / "transitions.jsonl"),
            "diagnostics_sha256": sha256_file(output / "grouped_diagnostics.json"),
            "preregistration_freeze_sha256": read_json(
                self.artifacts / "preregistration_freeze.json"
            )["freeze_sha256"],
            "consumed_seeds": consumed,
            "coverage": coverage(rows, self.config["discovery"]),
            "allow_updates_after_freeze": False,
            "official_test_used": False,
            "validation_used": False,
        }
        payload["freeze_sha256"] = canonical_sha256(payload)
        write_json(output / "controller_freeze.json", payload)
        return payload

    def _load_forest(self) -> tuple[ActionForestModel, dict[str, Any]]:
        self.verify_preregistration()
        output = self.artifacts / "discovery"
        frozen = read_json(output / "controller_freeze.json")
        content = {key: value for key, value in frozen.items() if key != "freeze_sha256"}
        if canonical_sha256(content) != frozen["freeze_sha256"]:
            raise RuntimeError("controller freeze content changed")
        if sha256_file(output / "controller.joblib") != frozen["controller_sha256"]:
            raise RuntimeError("controller file hash mismatch")
        forest = cast(ActionForestModel, joblib.load(output / "controller.joblib"))
        if forest.feature_names != FEATURE_NAMES:
            raise RuntimeError("frozen controller feature contract changed")
        return forest, frozen

    def _lifetime_config(self, config: dict[str, Any]) -> dict[str, Any]:
        compatible = copy.deepcopy(config)
        compatible["reward"] = {
            "opportunity_weight": 1.0,
            "retention_weight": 0.5,
            "adaptation_weight": 0.2,
            "cost_weight": 0.0,
            "damage_weight": 2.0,
            "retention_damage_margin": 0.0,
            "invalid_penalty": 1.0,
        }
        return resolved_lifetime_config(self.phase4_config, compatible)

    def _intervention(self, seed: int, family: str) -> str:
        values = [str(item) for item in self.config["discovery"]["balanced_interventions"]]
        family_index = [str(item) for item in self.config["discovery"]["families"]].index(
            family
        )
        return values[(seed + family_index) % len(values)]

    def _tracked_files(self) -> list[Path]:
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
        provenance = self.config["provenance"]
        paths = {
            "phase45_freeze": (self.project / str(provenance["phase45_freeze"])).resolve(),
            "phase46_preregistration": (
                self.project / str(provenance["phase46_preregistration"])
            ).resolve(),
            "phase46_controller": (
                self.project / str(provenance["phase46_controller"])
            ).resolve(),
            "phase46_controller_freeze": (
                self.project / str(provenance["phase46_controller_freeze"])
            ).resolve(),
            "phase46_final_freeze": (
                self.project / str(provenance["phase46_final_freeze"])
            ).resolve(),
            "phase4_config": self.phase4_config_path,
            "fashion_split": (
                self.project / str(provenance["fashion_split_manifest"])
            ).resolve(),
        }
        for family in ("text20", "har", "k49lt", "cifar100"):
            paths[f"{family}_manifest"] = self.multidomain_root / family / "manifest.json"
        for seed in self.config["source_seeds"]:
            seed = int(seed)
            paths[f"source_joint_g0_{seed}"] = (
                self.campaigns / f"EVOLVED_JOINT_seed{seed}" / "generation_000.json"
            )
            paths[f"source_joint_g20_{seed}"] = (
                self.campaigns / f"EVOLVED_JOINT_seed{seed}" / "generation_020.json"
            )
        return {key: sha256_file(path) for key, path in paths.items()}

    def _empty_cache(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def load_campaign(project: Path, config_path: Path | None = None) -> Phase47Campaign:
    path = config_path or project / "configs" / "canonical.yaml"
    config = _load_yaml(path)
    requested = str(config["runtime"]["requested_device"])
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Phase 4.7 requires CUDA")
    torch.set_num_threads(int(config["runtime"]["cpu_threads_per_worker"]))
    torch.use_deterministic_algorithms(bool(config["runtime"]["deterministic"]), warn_only=False)
    return Phase47Campaign(project, path, torch.device(requested))


def _load_yaml(path: Path) -> dict[str, Any]:
    return cast(
        dict[str, Any], OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    )


def _finite(row: dict[str, Any]) -> bool:
    return all(
        math.isfinite(float(row["metrics"][key]))
        for key in ("performance", "adaptation", "retention", "scalar_control")
    )

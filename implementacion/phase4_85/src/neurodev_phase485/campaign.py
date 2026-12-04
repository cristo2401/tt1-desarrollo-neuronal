"""Orquestación reanudable de entrenamiento curricular y evaluación Phase 4.85."""

from __future__ import annotations

import gc
import math
import platform
import socket
import time
from pathlib import Path
from typing import Any, cast

import joblib  # type: ignore[import-untyped]
import numpy as np
import torch
from neurodev_phase2.morphisms.compaction import parameter_count
from neurodev_phase4.evaluation.neural_lifetime import _move_optimizer
from neurodev_phase4.genome.birth import BirthSpec, birth_organism
from neurodev_phase4.genome.representation import TypedGenome
from neurodev_phase45.evaluation import nearest_static_width
from neurodev_phase45.genomes import SourceGenomes
from neurodev_phase46.controller import StructuralAction
from neurodev_phase46.data import TaskData
from neurodev_phase46.evaluation import _inject_branch, run_heuristic_lifetime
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
from neurodev_phase47.campaign import Phase47Campaign
from neurodev_phase47.runtime import _functional_redundancy_proxy, run_policy_lifetime47
from neurodev_phase48.campaign import Phase48Campaign as FrozenPhase48Campaign
from neurodev_phase475.campaign import Phase475Campaign
from neurodev_phase475.controller import BudgetedRandomPolicy, ControllerBundle
from omegaconf import OmegaConf

from neurodev_phase485.controller import (
    FittedQModel,
    RLControllerBundle,
    SafeFQIPolicy,
    genome_context,
)
from neurodev_phase485.data import KMNISTTrainReserved
from neurodev_phase485.transitions import curriculum_coverage, from_lifetime


class Phase485Campaign:
    def __init__(self, project: Path, config_path: Path, device: torch.device) -> None:
        self.project = project.resolve()
        self.config_path = config_path.resolve()
        self.config = _load_yaml(self.config_path)
        self.device = device
        self.artifacts = self.project / "artifacts"
        self.base = Phase47Campaign(self.project, self.config_path, device)
        provenance = self.config["provenance"]
        self.phase475_root = (self.project / str(provenance["phase475_root"])).resolve()
        self.p475 = Phase475Campaign(
            self.phase475_root,
            self.phase475_root / "configs" / "canonical.yaml",
            device,
        )
        self.phase47_root = (self.project / str(provenance["phase47_root"])).resolve()
        self.p47 = Phase47Campaign(
            self.phase47_root,
            self.phase47_root / "configs" / "canonical.yaml",
            device,
        )
        self.phase48_root = (self.project / str(provenance["phase48_root"])).resolve()
        self.p48 = FrozenPhase48Campaign(
            self.phase48_root,
            self.phase48_root / "configs" / "canonical.yaml",
            device,
        )
        self._kmnist: KMNISTTrainReserved | None = None

    def preregister(self) -> dict[str, Any]:
        path = self.artifacts / "preregistration_freeze.json"
        if path.exists():
            frozen = read_json(path)
            self.verify_preregistration(frozen)
            return frozen
        tracked = self._tracked_files()
        payload: dict[str, Any] = {
            "schema_version": "4.85.0",
            "status": "PREREGISTERED_FROZEN_NOT_RUN",
            "created_at_unix": time.time(),
            "config_sha256": sha256_file(self.config_path),
            "protocol_sha256": sha256_file(self.project / "docs" / "PROTOCOL.md"),
            "phase485_tree_sha256": tree_sha256(self.project, tracked),
            "tracked_files": [str(item.relative_to(self.project)) for item in tracked],
            "input_hashes": self._input_hashes(),
            "official_test_used": False,
            "validation_used": False,
        }
        payload["freeze_sha256"] = canonical_sha256(payload)
        write_json(path, payload)
        return payload

    def verify_preregistration(self, payload: dict[str, Any] | None = None) -> None:
        frozen = payload or read_json(self.artifacts / "preregistration_freeze.json")
        content = {key: value for key, value in frozen.items() if key != "freeze_sha256"}
        if canonical_sha256(content) != frozen["freeze_sha256"]:
            raise RuntimeError("Phase 4.85 preregistration content changed")
        if sha256_file(self.config_path) != frozen["config_sha256"]:
            raise RuntimeError("Phase 4.85 config changed after preregistration")
        tracked = [self.project / str(item) for item in frozen["tracked_files"]]
        if tree_sha256(self.project, tracked) != frozen["phase485_tree_sha256"]:
            raise RuntimeError("Phase 4.85 code/protocol changed after preregistration")
        if self._input_hashes() != frozen["input_hashes"]:
            raise RuntimeError("a frozen Phase 4.85 input changed")

    def run_pilot(self) -> dict[str, Any]:
        self.verify_preregistration()
        output = self.artifacts / f"pilot_{int(self.config['pilot_seed'])}"
        summary_path = output / "summary.json"
        if summary_path.exists():
            return read_json(summary_path)
        offline = self._offline_rows()
        q = FittedQModel.fit(offline, self.config["rl"])
        teacher = self.p475._load_bundle()[0]
        bundle = RLControllerBundle(q, teacher.prune, teacher)
        family = "fashion_evo"
        spec = self.family_spec(family)
        source = self.base.sources()[int(self.config["source_seeds"][0])]
        scenario = self.base.scenario(int(self.config["pilot_seed"]), family)
        genome = source.dev_neutral_learn_g20
        policy = self._policy(
            bundle,
            family,
            spec,
            genome,
            "g20_learning",
            epsilon=0.20,
            seed=scenario.streams.structure,
        )
        payload = run_policy_lifetime47(
            genome=genome,
            data=self.data(family),
            config=self.base.p47_lifetime_config,
            device=self.device,
            scenario=scenario,
            family=family,
            input_features=int(spec["input_features"]),
            classes=int(spec["classes"]),
            initial_width=int(self.config["model"]["initial_width"]),
            policy=policy,
        )
        transitions = from_lifetime(
            life_key=f"P485-PILOT:{family}:{self.config['pilot_seed']}",
            family=family,
            detail=payload["detail"],
            input_features=int(spec["input_features"]),
            classes=int(spec["classes"]),
            tasks=int(spec["task_groups"]),
            genome_profile="g20_learning",
            genome_features=genome_context(genome),
            hard_cap=int(self.config["structure"]["hard_parameter_cap"]),
            reward_config=self.config["reward"],
        )
        append_jsonl(output / "lives.jsonl", {"policy_audit": policy.audit_dict(), **payload})
        for row in transitions:
            append_jsonl(output / "transitions.jsonl", row)
        summary = {
            "schema_version": "4.85.0",
            "status": "PILOT_PASSED",
            "lives": 1,
            "transitions": len(transitions),
            "finite": _finite(payload),
            "all_feasible": bool(payload["metrics"]["feasible"]),
            "q_actions": sorted(action.value for action in q.estimators),
            "policy_audit": policy.audit_dict(),
            "official_test_used": False,
            "validation_used": False,
        }
        if not summary["finite"] or not summary["all_feasible"] or not transitions:
            summary["status"] = "PILOT_FAILED"
        write_json(summary_path, summary)
        return summary

    def train_curriculum(self) -> dict[str, Any]:
        self.verify_preregistration()
        pilot = read_json(
            self.artifacts / f"pilot_{int(self.config['pilot_seed'])}" / "summary.json"
        )
        if pilot["status"] != "PILOT_PASSED":
            raise RuntimeError("Phase 4.85 curriculum requires a passed pilot")
        output = self.artifacts / "curriculum"
        if (output / "controller_freeze.json").exists():
            return read_json(output / "summary.json")
        dataset = self._offline_rows()
        offline_count = len(dataset)
        teacher = self.p475._load_bundle()[0]
        prune = teacher.prune
        offline_q = FittedQModel.fit(dataset, self.config["rl"])
        joblib.dump(
            RLControllerBundle(offline_q, prune, teacher),
            output / "offline_controller.joblib",
            compress=3,
        )
        online: list[dict[str, Any]] = []
        stage_summaries: list[dict[str, Any]] = []
        for stage_index, stage in enumerate(self.config["curriculum"]["stages"]):
            q = FittedQModel.fit(dataset, self.config["rl"])
            stage_bundle = RLControllerBundle(q, prune, teacher)
            stage_rows: list[dict[str, Any]] = []
            stage_lives = 0
            for family_index, family_value in enumerate(stage["families"]):
                family = str(family_value)
                spec = self.family_spec(family)
                for profile_value in stage["genome_profiles"]:
                    profile = str(profile_value)
                    for seed_value in stage["seeds"]:
                        seed = int(seed_value)
                        source_seed = int(
                            self.config["source_seeds"][
                                (seed + family_index + stage_index)
                                % len(self.config["source_seeds"])
                            ]
                        )
                        source = self.base.sources()[source_seed]
                        genome = self._genome(source, profile)
                        scenario = self.base.scenario(seed, family)
                        policy = self._policy(
                            stage_bundle,
                            family,
                            spec,
                            genome,
                            profile,
                            epsilon=float(stage["epsilon"]),
                            seed=scenario.streams.structure,
                        )
                        payload = run_policy_lifetime47(
                            genome=genome,
                            data=self.data(family),
                            config=self.base.p47_lifetime_config,
                            device=self.device,
                            scenario=scenario,
                            family=family,
                            input_features=int(spec["input_features"]),
                            classes=int(spec["classes"]),
                            initial_width=int(self.config["model"]["initial_width"]),
                            policy=policy,
                        )
                        life_key = (
                            f"P485-CURRICULUM:{stage['name']}:{family}:"
                            f"{profile}:{source_seed}:{seed}"
                        )
                        transitions = from_lifetime(
                            life_key=life_key,
                            family=family,
                            detail=payload["detail"],
                            input_features=int(spec["input_features"]),
                            classes=int(spec["classes"]),
                            tasks=int(spec["task_groups"]),
                            genome_profile=profile,
                            genome_features=genome_context(genome),
                            hard_cap=int(self.config["structure"]["hard_parameter_cap"]),
                            reward_config=self.config["reward"],
                        )
                        stage_rows.extend(transitions)
                        append_jsonl(
                            output / "lives.jsonl",
                            {
                                "life_key": life_key,
                                "stage": str(stage["name"]),
                                "genome_profile": profile,
                                "source_seed": source_seed,
                                "curriculum_seed": seed,
                                "policy_audit": policy.audit_dict(),
                                **payload,
                            },
                        )
                        stage_lives += 1
                        gc.collect()
                        self.base._empty_cache()
            dataset.extend(stage_rows)
            online.extend(stage_rows)
            stage_summary = {
                "index": stage_index,
                "name": str(stage["name"]),
                "epsilon": float(stage["epsilon"]),
                "lives": stage_lives,
                "transitions": len(stage_rows),
                "mean_reward": float(np.mean([row["reward"] for row in stage_rows])),
                "dataset_after": len(dataset),
            }
            stage_summaries.append(stage_summary)
            write_json(output / f"stage_{stage_index:02d}_summary.json", stage_summary)
        for row in dataset:
            append_jsonl(output / "transitions.jsonl", row)
        current = curriculum_coverage(dataset, len(online), self.config["curriculum"])
        summary: dict[str, Any] = {
            "schema_version": "4.85.0",
            "status": "CURRICULUM_INSUFFICIENT",
            "offline_transitions": offline_count,
            "online_transitions": len(online),
            "stages": stage_summaries,
            "coverage": current,
            "official_test_used": False,
            "validation_used": False,
        }
        if current["passed"]:
            final_q = FittedQModel.fit(dataset, self.config["rl"])
            frozen = self._freeze_controllers(final_q, prune, dataset)
            summary["status"] = "CURRICULUM_FROZEN"
            summary["controller_freeze_sha256"] = frozen["freeze_sha256"]
        write_json(output / "summary.json", summary)
        return summary

    def run_evaluation_shard(self, shard_index: int, shard_count: int) -> dict[str, Any]:
        if not 0 <= shard_index < shard_count:
            raise ValueError("invalid shard index")
        final, offline, frozen = self._load_controllers()
        bundle475, frozen475 = self.p475._load_bundle()
        bundle48, _, frozen48 = self.p48._load_controllers()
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
            source = self.base.sources()[source_seed]
            spec = self.family_spec(family)
            scenario = self.base.scenario(seed, family)
            conditions = [str(value) for value in evaluation["conditions"]]
            offset = (seed + source_seed + sum(ord(char) for char in family)) % len(conditions)
            ordered = [*conditions[offset:], *conditions[:offset]]
            target: int | None = None
            deferred_static = False
            for condition in ordered:
                if condition == "STATIC85_MATCHED" and target is None:
                    deferred_static = True
                    continue
                row = self._evaluation_life(
                    condition,
                    source,
                    source_seed,
                    seed,
                    family,
                    spec,
                    scenario,
                    final,
                    offline,
                    bundle475,
                    bundle48,
                    frozen,
                    frozen475,
                    frozen48,
                    completed,
                    path,
                    static_target=target,
                )
                if condition == "RESIDUAL85_G20":
                    target = int(row["detail"]["parameters_final"])
            if deferred_static:
                if target is None:
                    raise RuntimeError("counterbalanced evaluation never ran main condition")
                self._evaluation_life(
                    "STATIC85_MATCHED",
                    source,
                    source_seed,
                    seed,
                    family,
                    spec,
                    scenario,
                    final,
                    offline,
                    bundle475,
                    bundle48,
                    frozen,
                    frozen475,
                    frozen48,
                    completed,
                    path,
                    static_target=target,
                )
            gc.collect()
            self.base._empty_cache()
        rows = read_jsonl(path)
        summary = {
            "schema_version": "4.85.0",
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
        _, _, frozen = self._load_controllers()
        canonical = self.artifacts / "canonical"
        merged = canonical / "lives.jsonl"
        if merged.exists():
            raise RuntimeError("canonical lives already merged")
        rows: list[dict[str, Any]] = []
        for index in range(shard_count):
            summary = read_json(canonical / "shards" / f"summary_shard_{index:02d}.json")
            part = read_jsonl(canonical / "shards" / f"lives_shard_{index:02d}.jsonl")
            if (
                summary["status"] != "SHARD_COMPLETED"
                or canonical_sha256(part) != summary["records_sha256"]
            ):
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
            raise RuntimeError(f"expected {expected} unique lives")
        for row in rows:
            append_jsonl(merged, row)
        manifest = {
            "schema_version": "4.85.0",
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
        final, _, frozen = self._load_controllers()
        canonical = self.artifacts / "canonical"
        path = canonical / "pruning_probe.json"
        if path.exists():
            return read_json(path)
        transitions = read_jsonl(self.artifacts / "curriculum" / "transitions.jsonl")
        base_context = np.median(
            np.asarray([row["context"][:11] for row in transitions], dtype=np.float64), axis=0
        )
        family = "fashion_meta"
        spec = self.family_spec(family)
        source = self.base.sources()[int(self.config["source_seeds"][0])]
        structure = self.base.p47_lifetime_config["structure"]
        maturity = int(structure["minimum_prune_age"])
        hard_cap = int(structure["hard_parameter_cap"])
        rows: list[dict[str, Any]] = []
        for seed_value in self.config["pruning_probe"]["seeds"]:
            seed = int(seed_value)
            scenario = self.base.scenario(seed, family)
            tasks = self.data(family).tasks(scenario.partition, scenario.task_order_seed)
            for width_value in self.config["pruning_probe"]["widths"]:
                width = int(width_value)
                for branch in ("dormant", "active_control"):
                    organism = birth_organism(
                        source.neutral,
                        BirthSpec(
                            birth_id=f"p48-probe-{seed}-{width}-{branch}",
                            birth_seed=scenario.streams.birth,
                            replay_seed=scenario.streams.replay,
                            input_features=int(spec["input_features"]),
                            hidden_width=width,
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
                    context = [float(value) for value in base_context]
                    context[4] = 0.75
                    context[5] = parameter_count(model) / hard_cap
                    context[6] = context[5]
                    context[7] = redundancy
                    policy = self._policy(
                        final,
                        family,
                        spec,
                        source.dev_neutral_learn_g20,
                        "g20_learning",
                        seed=scenario.streams.structure,
                    )
                    action = policy.select(
                        tuple(context), (StructuralAction.NOOP, StructuralAction.PRUNE)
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
                            "probe_key": f"P485-PRUNE:{seed}:{width}:{branch}",
                            "seed": seed,
                            "width": width,
                            "branch_type": branch,
                            "redundancy": redundancy,
                            "selected_action": action.value,
                            "accepted": action is StructuralAction.PRUNE and outcome.committed,
                            "damage": outcome.damage,
                            "reason": outcome.reason,
                            "policy_audit": policy.audit_dict(),
                        }
                    )
        payload = {
            "schema_version": "4.85.0",
            "status": "COMPLETED",
            "controller_freeze_sha256": frozen["freeze_sha256"],
            "controller_updated": False,
            "rows": rows,
            "rows_sha256": canonical_sha256(rows),
        }
        write_json(path, payload)
        return payload

    def data(self, family: str) -> TaskData:
        if family != "kmnist_holdout":
            return self.base.data(family)
        if self._kmnist is None:
            provenance = self.config["provenance"]
            self._kmnist = KMNISTTrainReserved(
                (self.project / str(provenance["kmnist_train_images"])).resolve(),
                (self.project / str(provenance["kmnist_train_labels"])).resolve(),
            )
        return self._kmnist

    def family_spec(self, family: str) -> dict[str, Any]:
        return cast(dict[str, Any], self.config["families"][family])

    def _evaluation_life(
        self,
        condition: str,
        source: SourceGenomes,
        source_seed: int,
        evaluation_seed: int,
        family: str,
        spec: dict[str, Any],
        scenario: Any,
        final: RLControllerBundle,
        offline: RLControllerBundle,
        bundle475: ControllerBundle,
        bundle48: Any,
        frozen: dict[str, Any],
        frozen475: dict[str, Any],
        frozen48: dict[str, Any],
        completed: set[str],
        path: Path,
        *,
        static_target: int | None = None,
    ) -> dict[str, Any]:
        key = f"EVALUATION:{family}:{source_seed}:{evaluation_seed}:{condition}"
        if key in completed:
            return next(row for row in read_jsonl(path) if row["record_key"] == key)
        initial_width = int(self.config["model"]["initial_width"])
        policy_audit: dict[str, Any] | None = None
        if condition in {
            "RESIDUAL85_G20",
            "RESIDUAL85_NEUTRAL",
            "RESIDUAL85_OFFLINE_G20",
        }:
            bundle = offline if condition == "RESIDUAL85_OFFLINE_G20" else final
            profile = "neutral" if condition == "RESIDUAL85_NEUTRAL" else "g20_learning"
            genome = self._genome(source, profile)
            policy = self._policy(
                bundle,
                family,
                spec,
                genome,
                profile,
                seed=scenario.streams.structure,
            )
            payload = run_policy_lifetime47(
                genome=genome,
                data=self.data(family),
                config=self.base.p47_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=policy,
            )
            policy_audit = {**policy.audit_dict(), "genome_profile": profile}
        elif condition == "RL48_G20":
            policy48 = self.p48._policy(
                bundle48,
                family,
                spec,
                seed=scenario.streams.structure,
            )
            payload = run_policy_lifetime47(
                genome=source.dev_neutral_learn_g20,
                data=self.data(family),
                config=self.base.p47_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=policy48,
            )
            policy_audit = {
                **policy48.audit_dict(),
                "genome_profile": "g20_learning",
                "controller_freeze_sha256": frozen48["freeze_sha256"],
            }
        elif condition in {"LEARNED475_G20", "LEARNED475_NEUTRAL"}:
            budget_aliases = self.config["evaluation"].get("phase475_budget_aliases", {})
            budget_family = str(budget_aliases.get(family, family))
            policy475 = self.p475._policy(bundle475, budget_family, spec)
            profile = "g20_learning" if condition == "LEARNED475_G20" else "neutral"
            genome = self._genome(source, profile)
            payload = run_policy_lifetime47(
                genome=genome,
                data=self.data(family),
                config=self.p475.base.p47_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=policy475,
            )
            policy_audit = {
                **policy475.audit_dict(),
                "evaluated_family": family,
                "budget_family": budget_family,
                "genome_profile": profile,
                "controller_freeze_sha256": frozen475["freeze_sha256"],
            }
        elif condition == "RANDOM85_G20":
            random_policy = BudgetedRandomPolicy(
                scenario.streams.structure,
                self.p475.config["controller"]["random_weights"],
                maximum_growth_actions=self._growth_budget(family),
                maximum_compute_pressure=self._compute_envelope(family),
            )
            payload = run_policy_lifetime47(
                genome=source.dev_neutral_learn_g20,
                data=self.data(family),
                config=self.base.p47_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=random_policy,
            )
            policy_audit = {
                "policy": "P485_BUDGETED_RANDOM_SAFE",
                "genome_profile": "g20_learning",
                "growth_actions": random_policy.growth_actions,
            }
        else:
            mapping = {
                "HEURISTIC_G20_DEV": (source.dev_g20_learn_neutral, True),
                "NO_GROWTH_G20_LEARN": (source.dev_neutral_learn_g20, False),
                "STATIC85_MATCHED": (source.dev_neutral_learn_g20, False),
            }
            if condition not in mapping:
                raise ValueError(f"unknown Phase 4.85 condition {condition}")
            genome, growth = mapping[condition]
            if condition == "STATIC85_MATCHED":
                if static_target is None:
                    raise RuntimeError("static match requires paired target")
                initial_width = nearest_static_width(
                    int(spec["input_features"]), int(spec["classes"]), static_target
                )
            payload = run_heuristic_lifetime(
                genome=genome,
                data=self.data(family),
                config=self.base.p47_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                allow_growth=growth,
            )
        row = {
            "schema_version": "4.85.0",
            "record_key": key,
            "experiment": "P485_FROZEN_EVALUATION",
            "condition": condition,
            "source_seed": source_seed,
            "evaluation_seed": evaluation_seed,
            "controller_freeze_sha256": frozen["freeze_sha256"],
            "controller_updated": False,
            "policy_audit": policy_audit,
            **payload,
        }
        if condition == "STATIC85_MATCHED":
            row["matched_target_parameters"] = static_target
            row["matched_parameter_error"] = int(payload["detail"]["parameters_final"]) - int(
                cast(int, static_target)
            )
        append_jsonl(path, row)
        completed.add(key)
        return row

    def _policy(
        self,
        bundle: RLControllerBundle,
        family: str,
        spec: dict[str, Any],
        genome: TypedGenome,
        genome_profile: str,
        *,
        epsilon: float = 0.0,
        seed: int = 0,
    ) -> SafeFQIPolicy:
        config = self.config["rl"]
        return SafeFQIPolicy(
            bundle,
            family=family,
            input_features=int(spec["input_features"]),
            classes=int(spec["classes"]),
            tasks=int(spec["task_groups"]),
            genome_features=genome_context(genome),
            selection_uncertainty_beta=float(config["selection_uncertainty_beta"]),
            margin=float(config["margin"]),
            teacher_override_tolerance=float(config["teacher_override_tolerance"]),
            teacher_uncertainty_beta=float(config["teacher_uncertainty_beta"]),
            teacher_margin=float(config["teacher_margin"]),
            teacher_minimum_samples_per_action=int(config["teacher_minimum_samples_per_action"]),
            teacher_support_tolerance_fraction=float(config["teacher_support_tolerance_fraction"]),
            minimum_prune_safe_probability_lcb=float(config["minimum_prune_safe_probability_lcb"]),
            maximum_growth_actions=self._growth_budget(family),
            maximum_compute_pressure=self._compute_envelope(family),
            epsilon=epsilon,
            seed=seed,
        )

    @staticmethod
    def _genome(source: SourceGenomes, profile: str) -> TypedGenome:
        mapping = {
            "neutral": source.neutral,
            "g20_learning": source.dev_neutral_learn_g20,
        }
        try:
            return mapping[profile]
        except KeyError as error:
            raise ValueError(f"unknown genome profile {profile!r}") from error

    def _freeze_controllers(
        self,
        final_q: FittedQModel,
        prune: Any,
        rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        output = self.artifacts / "curriculum"
        teacher = self.p475._load_bundle()[0]
        final = RLControllerBundle(final_q, prune, teacher)
        joblib.dump(final, output / "controller.joblib", compress=3)
        write_json(output / "controller_audit.json", final_q.audit_dict())
        payload: dict[str, Any] = {
            "schema_version": "4.85.0",
            "status": "RL_CONTROLLER_FROZEN",
            "created_at_unix": time.time(),
            "controller_sha256": sha256_file(output / "controller.joblib"),
            "offline_controller_sha256": sha256_file(output / "offline_controller.joblib"),
            "controller_audit_sha256": sha256_file(output / "controller_audit.json"),
            "transitions_sha256": sha256_file(output / "transitions.jsonl"),
            "dataset_sha256": canonical_sha256(rows),
            "preregistration_freeze_sha256": read_json(
                self.artifacts / "preregistration_freeze.json"
            )["freeze_sha256"],
            "coverage": curriculum_coverage(
                rows,
                len(rows) - len(self._offline_rows()),
                self.config["curriculum"],
            ),
            "allow_updates_after_freeze": False,
            "official_test_used": False,
            "validation_used": False,
        }
        payload["freeze_sha256"] = canonical_sha256(payload)
        write_json(output / "controller_freeze.json", payload)
        return payload

    def _load_controllers(
        self,
    ) -> tuple[RLControllerBundle, RLControllerBundle, dict[str, Any]]:
        self.verify_preregistration()
        output = self.artifacts / "curriculum"
        frozen = read_json(output / "controller_freeze.json")
        content = {key: value for key, value in frozen.items() if key != "freeze_sha256"}
        if canonical_sha256(content) != frozen["freeze_sha256"]:
            raise RuntimeError("Phase 4.85 controller freeze changed")
        for name, key in (
            ("controller.joblib", "controller_sha256"),
            ("offline_controller.joblib", "offline_controller_sha256"),
        ):
            if sha256_file(output / name) != frozen[key]:
                raise RuntimeError(f"Phase 4.85 {name} hash mismatch")
        final = cast(RLControllerBundle, joblib.load(output / "controller.joblib"))
        offline = cast(RLControllerBundle, joblib.load(output / "offline_controller.joblib"))
        return final, offline, frozen

    def _offline_rows(self) -> list[dict[str, Any]]:
        source = (self.project / str(self.config["curriculum"]["offline_source"])).resolve()
        neutral = self.base.sources()[int(self.config["source_seeds"][0])].neutral
        inherited = genome_context(neutral)
        rows: list[dict[str, Any]] = []
        for raw in read_jsonl(source):
            row = dict(raw)
            context = list(row["context"])
            if len(context) == 14:
                row["context"] = [*context, *inherited]
            next_context = row.get("next_context")
            if next_context is not None and len(next_context) == 14:
                row["next_context"] = [*list(next_context), *inherited]
            row["genome_profile"] = str(row.get("genome_profile", "neutral"))
            row["origin"] = "P48_FROZEN_INHERITED"
            rows.append(row)
        return rows

    def _growth_budget(self, family: str) -> int:
        return int(self.config["rl"]["maximum_growth_actions_by_family"][family])

    def _compute_envelope(self, family: str) -> float:
        return float(self.config["rl"]["maximum_compute_pressure_by_family"][family])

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
        return sorted({item.resolve() for item in candidates})

    def _input_hashes(self) -> dict[str, str]:
        hashes = dict(self.base._input_hashes())
        provenance = self.config["provenance"]
        for key in (
            "phase475_preregistration",
            "phase475_controller",
            "phase475_controller_freeze",
            "phase475_transitions",
            "phase475_final_freeze",
            "phase475_amendment_freeze",
            "phase48_preregistration",
            "phase48_controller",
            "phase48_controller_freeze",
            "phase48_transitions",
            "phase48_final_freeze",
            "kmnist_train_images",
            "kmnist_train_labels",
        ):
            hashes[key] = sha256_file((self.project / str(provenance[key])).resolve())
        return hashes


def load_campaign(project: Path, config_path: Path | None = None) -> Phase485Campaign:
    path = config_path or project / "configs" / "canonical.yaml"
    config = _load_yaml(path)
    requested = str(config["runtime"]["requested_device"])
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Phase 4.85 requires CUDA")
    torch.set_num_threads(int(config["runtime"]["cpu_threads_per_worker"]))
    torch.use_deterministic_algorithms(bool(config["runtime"]["deterministic"]), warn_only=False)
    return Phase485Campaign(project, path, torch.device(requested))


def _load_yaml(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], OmegaConf.to_container(OmegaConf.load(path), resolve=True))


def _finite(row: dict[str, Any]) -> bool:
    return all(
        math.isfinite(float(row["metrics"][key]))
        for key in ("performance", "adaptation", "retention", "scalar_control")
    )

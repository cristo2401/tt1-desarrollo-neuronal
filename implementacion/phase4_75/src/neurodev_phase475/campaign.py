"""Campaña reanudable, preregistrada y congelada de Phase 4.75."""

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
import numpy as np
import torch
from neurodev_phase2.morphisms.compaction import parameter_count
from neurodev_phase4.evaluation.neural_lifetime import _move_optimizer
from neurodev_phase4.genome.birth import BirthSpec, birth_organism
from neurodev_phase45.evaluation import nearest_static_width
from neurodev_phase45.genomes import SourceGenomes
from neurodev_phase46.campaign import ScriptedSafePolicy
from neurodev_phase46.controller import StructuralAction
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
from neurodev_phase47.controller import (
    FEATURE_NAMES,
    ActionForestModel,
    AlternatingRandomPolicy,
    ConservativeForestPolicy,
    augment_context,
)
from neurodev_phase47.discovery import build_transitions, grouped_diagnostics
from neurodev_phase47.runtime import _functional_redundancy_proxy, run_policy_lifetime47
from omegaconf import OmegaConf

from neurodev_phase475.controller import (
    BudgetedRandomPolicy,
    ConstrainedTwoStagePolicy,
    ControllerBundle,
    PruneSafetyCalibrator,
)
from neurodev_phase475.discovery import add_successors, coverage


class Phase475Campaign:
    def __init__(self, project: Path, config_path: Path, device: torch.device) -> None:
        self.project = project.resolve()
        self.config_path = config_path.resolve()
        self.config = _load_yaml(self.config_path)
        self.device = device
        self.artifacts = self.project / "artifacts"
        self.base = Phase47Campaign(self.project, self.config_path, device)
        provenance = self.config["provenance"]
        self.phase47_root = (self.project / str(provenance["phase47_root"])).resolve()
        self.phase47 = Phase47Campaign(
            self.phase47_root,
            self.phase47_root / "configs" / "canonical.yaml",
            device,
        )

    def preregister(self) -> dict[str, Any]:
        path = self.artifacts / "preregistration_freeze.json"
        if path.exists():
            frozen = read_json(path)
            self.verify_preregistration(frozen)
            return frozen
        tracked = self._tracked_files()
        payload: dict[str, Any] = {
            "schema_version": "4.75.0",
            "status": "PREREGISTERED_FROZEN_NOT_RUN",
            "created_at_unix": time.time(),
            "config_sha256": sha256_file(self.config_path),
            "protocol_sha256": sha256_file(self.project / "docs" / "PROTOCOL.md"),
            "phase475_tree_sha256": tree_sha256(self.project, tracked),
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
        expected = str(frozen["freeze_sha256"])
        content = {key: value for key, value in frozen.items() if key != "freeze_sha256"}
        if canonical_sha256(content) != expected:
            raise RuntimeError("Phase 4.75 preregistration content changed")
        if sha256_file(self.config_path) != frozen["config_sha256"]:
            raise RuntimeError("Phase 4.75 config changed after preregistration")
        tracked = [self.project / str(item) for item in frozen["tracked_files"]]
        if tree_sha256(self.project, tracked) != frozen["phase475_tree_sha256"]:
            raise RuntimeError("Phase 4.75 code/protocol changed after preregistration")
        if self._input_hashes() != frozen["input_hashes"]:
            raise RuntimeError("a frozen input to Phase 4.75 changed")

    def run_pilot(self) -> dict[str, Any]:
        self.verify_preregistration()
        output = self.artifacts / f"pilot_{int(self.config['pilot_seed'])}"
        summary_path = output / "summary.json"
        if summary_path.exists():
            return read_json(summary_path)
        source = self.base.sources()[int(self.config["source_seeds"][0])]
        family = "fashion_evo"
        spec = self.base.family_spec(family)
        scenario = self.base.scenario(int(self.config["pilot_seed"]), family)
        config = copy.deepcopy(self.base.p47_lifetime_config)
        config["training"]["probe_size"] = 128
        config["structure"]["minimum_prune_age"] = 30
        cases = (
            ("ordinary", ScriptedSafePolicy((StructuralAction.WIDEN, StructuralAction.ADD_BLOCK))),
            ("dormant", ScriptedSafePolicy((StructuralAction.PRUNE,))),
            ("active_control", ScriptedSafePolicy((StructuralAction.PRUNE,))),
        )
        rows: list[dict[str, Any]] = []
        for intervention, policy in cases:
            payload = run_policy_lifetime47(
                genome=source.neutral,
                data=self.base.data(family),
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
            append_jsonl(output / "lives.jsonl", row)
            rows.append(row)
        events = [event for row in rows for event in row["detail"]["action_events"]]
        actions = {str(event["action"]) for event in events}
        redundancies = [float(event["context"]["redundancy"]) for event in events]
        summary: dict[str, Any] = {
            "schema_version": "4.75.0",
            "status": "PILOT_PASSED",
            "lives": len(rows),
            "finite": all(_finite(row) for row in rows),
            "all_feasible": all(bool(row["metrics"]["feasible"]) for row in rows),
            "observed_actions": sorted(actions),
            "redundancy_range": [min(redundancies), max(redundancies)],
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
            raise RuntimeError("Phase 4.75 discovery requires a passed pilot")
        output = self.artifacts / "discovery"
        if (output / "controller_freeze.json").exists():
            return read_json(output / "summary.json")
        inherited = [
            dict(row)
            for row in read_jsonl(
                self.phase47_root / "artifacts" / "discovery" / "transitions.jsonl"
            )
        ]
        for row in inherited:
            row["schema_version"] = "4.75.0"
            row["origin"] = "P47_FROZEN_RANDOM_DISCOVERY"
        new_rows, lives = self._collect_random_discovery(output)
        probe_rows = self._collect_targeted_prunes([*inherited, *new_rows])
        all_rows = add_successors([*inherited, *new_rows, *probe_rows])
        transitions_path = output / "transitions.jsonl"
        for row in all_rows:
            append_jsonl(transitions_path, row)
        current = coverage(all_rows, self.config["discovery"])
        summary: dict[str, Any] = {
            "schema_version": "4.75.0",
            "status": "DISCOVERY_INSUFFICIENT",
            "inherited_transitions": len(inherited),
            "new_random_transitions": len(new_rows),
            "targeted_prune_transitions": len(probe_rows),
            "lives": lives,
            "coverage": current,
            "official_test_used": False,
            "validation_used": False,
        }
        if current["passed"]:
            frozen = self._fit_and_freeze(all_rows)
            summary["status"] = "DISCOVERY_FROZEN"
            summary["controller_freeze_sha256"] = frozen["freeze_sha256"]
        write_json(output / "summary.json", summary)
        return summary

    def run_evaluation_shard(self, shard_index: int, shard_count: int) -> dict[str, Any]:
        if not 0 <= shard_index < shard_count:
            raise ValueError("invalid shard index")
        bundle, frozen = self._load_bundle()
        forest47, frozen47 = self.phase47._load_forest()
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
            spec = self.base.family_spec(family)
            scenario = self.base.scenario(seed, family)
            learned = self._evaluation_life(
                "LEARNED475_SAFE",
                source,
                source_seed,
                seed,
                family,
                spec,
                scenario,
                bundle,
                forest47,
                frozen,
                frozen47,
                completed,
                path,
            )
            target = int(learned["detail"]["parameters_final"])
            for condition in evaluation["conditions"]:
                if condition == "LEARNED475_SAFE":
                    continue
                self._evaluation_life(
                    str(condition),
                    source,
                    source_seed,
                    seed,
                    family,
                    spec,
                    scenario,
                    bundle,
                    forest47,
                    frozen,
                    frozen47,
                    completed,
                    path,
                    static_target=target,
                )
            gc.collect()
            self.base._empty_cache()
        rows = read_jsonl(path)
        summary = {
            "schema_version": "4.75.0",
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
        _, frozen = self._load_bundle()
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
            raise RuntimeError(f"expected {expected} unique lives, observed {len(rows)}")
        for row in rows:
            append_jsonl(merged, row)
        manifest = {
            "schema_version": "4.75.0",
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
        bundle, frozen = self._load_bundle()
        canonical = self.artifacts / "canonical"
        path = canonical / "pruning_probe.json"
        if path.exists():
            return read_json(path)
        if not (canonical / "manifest.json").exists():
            raise RuntimeError("pruning probe requires merged evaluation")
        rows = self._direct_prune_rows(
            families=("fashion_meta",),
            seeds=[int(value) for value in self.config["pruning_probe"]["seeds"]],
            widths=[int(value) for value in self.config["pruning_probe"]["widths"]],
            bundle=bundle,
            execute_policy=True,
        )
        payload = {
            "schema_version": "4.75.0",
            "status": "COMPLETED",
            "controller_freeze_sha256": frozen["freeze_sha256"],
            "controller_updated": False,
            "rows": rows,
            "rows_sha256": canonical_sha256(rows),
        }
        write_json(path, payload)
        return payload

    def _collect_random_discovery(self, output: Path) -> tuple[list[dict[str, Any]], int]:
        lives_path = output / "random_lives.jsonl"
        rows: list[dict[str, Any]] = []
        source_seed = int(self.config["source_seeds"][0])
        source = self.base.sources()[source_seed]
        discovery = self.config["discovery"]
        for seed in discovery["seeds"]:
            for family_value in discovery["families"]:
                family = str(family_value)
                spec = self.base.family_spec(family)
                scenario = self.base.scenario(int(seed), family)
                policy = AlternatingRandomPolicy(
                    scenario.streams.structure,
                    self.config["controller"]["random_weights"],
                )
                intervention = self._intervention(int(seed), family)
                payload = run_policy_lifetime47(
                    genome=source.neutral,
                    data=self.base.data(family),
                    config=self.base.p47_lifetime_config,
                    device=self.device,
                    scenario=scenario,
                    family=family,
                    input_features=int(spec["input_features"]),
                    classes=int(spec["classes"]),
                    initial_width=int(self.config["model"]["initial_width"]),
                    policy=policy,
                    intervention=intervention,
                )
                life_key = f"P475-DISCOVERY:{family}:{source_seed}:{seed}"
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
                for row in transitions:
                    row["schema_version"] = "4.75.0"
                    row["origin"] = "P475_RANDOM_RECOVERY_DISCOVERY"
                rows.extend(transitions)
                append_jsonl(
                    lives_path,
                    {
                        "life_key": life_key,
                        "source_seed": source_seed,
                        "discovery_seed": int(seed),
                        "intervention": intervention,
                        "eligible_transitions": len(transitions),
                        **payload,
                    },
                )
                gc.collect()
                self.base._empty_cache()
        return rows, len(read_jsonl(lives_path))

    def _collect_targeted_prunes(
        self, reference_rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        base_context = np.median(
            np.asarray([row["context"][:11] for row in reference_rows], dtype=np.float64),
            axis=0,
        )
        rows = self._direct_prune_rows(
            families=tuple(str(value) for value in self.config["discovery"]["families"]),
            seeds=[int(value) for value in self.config["discovery"]["targeted_prune_seeds"]],
            widths=[int(value) for value in self.config["discovery"]["targeted_prune_widths"]],
            base_context=tuple(float(value) for value in base_context),
        )
        return rows

    def _direct_prune_rows(
        self,
        *,
        families: tuple[str, ...],
        seeds: list[int],
        widths: list[int],
        base_context: tuple[float, ...] | None = None,
        bundle: ControllerBundle | None = None,
        execute_policy: bool = False,
    ) -> list[dict[str, Any]]:
        source = self.base.sources()[int(self.config["source_seeds"][0])]
        structure = self.base.p47_lifetime_config["structure"]
        maturity = int(structure["minimum_prune_age"])
        hard_cap = int(structure["hard_parameter_cap"])
        rows: list[dict[str, Any]] = []
        for family in families:
            spec = self.base.family_spec(family)
            for seed in seeds:
                scenario = self.base.scenario(seed, family)
                tasks = self.base.data(family).tasks(scenario.partition, scenario.task_order_seed)
                for width in widths:
                    for branch in ("dormant", "active_control"):
                        organism = birth_organism(
                            source.neutral,
                            BirthSpec(
                                birth_id=f"p475-probe-{family}-{seed}-{width}-{branch}",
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
                        context = list(base_context or (0.0,) * 11)
                        context[4] = 0.75
                        context[5] = parameter_count(model) / hard_cap
                        context[6] = context[5]
                        context[7] = redundancy
                        full = augment_context(
                            context,
                            input_features=int(spec["input_features"]),
                            classes=int(spec["classes"]),
                            tasks=int(spec["task_groups"]),
                        )
                        if execute_policy:
                            if bundle is None:
                                raise ValueError("confirmatory probe requires controller bundle")
                            policy = self._policy(bundle, family, spec)
                            action = policy.select(
                                tuple(context),
                                (StructuralAction.NOOP, StructuralAction.PRUNE),
                            )
                        else:
                            policy = None
                            action = StructuralAction.PRUNE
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
                        safe = branch == "dormant"
                        release = max(0, -int(outcome.parameter_delta)) / hard_cap
                        reward = 0.10 + 2.25 * release if safe else -0.50 - 3.0 * outcome.damage
                        key = f"P475-PRUNE:{family}:{seed}:{width}:{branch}"
                        if execute_policy:
                            rows.append(
                                {
                                    "probe_key": key,
                                    "family": family,
                                    "seed": seed,
                                    "width": width,
                                    "branch_type": branch,
                                    "redundancy": redundancy,
                                    "parameter_pressure": context[5],
                                    "selected_action": action.value,
                                    "accepted": action is StructuralAction.PRUNE
                                    and outcome.committed,
                                    "damage": outcome.damage,
                                    "reason": outcome.reason,
                                    "policy_audit": policy.audit_dict()
                                    if policy is not None
                                    else None,
                                }
                            )
                        else:
                            rows.append(
                                {
                                    "schema_version": "4.75.0",
                                    "transition_key": key,
                                    "life_key": key,
                                    "family": family,
                                    "task": "TARGETED_PRUNE",
                                    "decision_step": maturity,
                                    "action": "PRUNE",
                                    "valid_actions": ["NOOP", "PRUNE"],
                                    "context": list(full),
                                    "reward": reward,
                                    "short_progress": reward,
                                    "long_progress": reward,
                                    "structural_burden": -release,
                                    "propensity": 1.0,
                                    "parameter_delta": int(outcome.parameter_delta),
                                    "damage": float(outcome.damage),
                                    "invalid": bool(outcome.invalid),
                                    "committed": bool(outcome.committed),
                                    "safe_prune": safe,
                                    "branch_type": branch,
                                    "origin": "P475_TARGETED_PRUNE_INTERVENTION",
                                }
                            )
        return rows

    def _evaluation_life(
        self,
        condition: str,
        source: SourceGenomes,
        source_seed: int,
        evaluation_seed: int,
        family: str,
        spec: dict[str, Any],
        scenario: Any,
        bundle: ControllerBundle,
        forest47: ActionForestModel,
        frozen: dict[str, Any],
        frozen47: dict[str, Any],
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
        if condition in {"LEARNED475_SAFE", "LEARNED475_NO_PRUNE"}:
            policy = self._policy(
                bundle,
                family,
                spec,
                allow_prune=condition == "LEARNED475_SAFE",
            )
            payload = run_policy_lifetime47(
                genome=source.neutral,
                data=self.base.data(family),
                config=self.base.p47_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=policy,
            )
            policy_audit = policy.audit_dict()
        elif condition == "LEARNED47_SAFE":
            policy47 = ConservativeForestPolicy(
                forest47,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                tasks=int(spec["task_groups"]),
                margin=float(self.phase47.config["controller"]["margin"]),
                uncertainty_beta=float(self.phase47.config["controller"]["uncertainty_beta"]),
                minimum_samples_per_action=int(
                    self.phase47.config["controller"]["minimum_samples_per_action"]
                ),
            )
            payload = run_policy_lifetime47(
                genome=source.neutral,
                data=self.base.data(family),
                config=self.phase47.p47_lifetime_config,
                device=self.device,
                scenario=scenario,
                family=family,
                input_features=int(spec["input_features"]),
                classes=int(spec["classes"]),
                initial_width=initial_width,
                policy=policy47,
            )
            policy_audit = {
                "policy": "P47_EXTRA_TREES_LCB_FROZEN",
                "controller_freeze_sha256": frozen47["freeze_sha256"],
                "ood_count": policy47.ood_count,
                "reason_counts": policy47.reason_counts,
            }
        elif condition == "RANDOM475_SAFE":
            random_policy = BudgetedRandomPolicy(
                scenario.streams.structure,
                self.config["controller"]["random_weights"],
                maximum_growth_actions=self._growth_budget(family),
                maximum_compute_pressure=self._compute_envelope(family),
            )
            payload = run_policy_lifetime47(
                genome=source.neutral,
                data=self.base.data(family),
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
                "policy": "P475_BUDGETED_RANDOM_SAFE",
                "growth_actions": random_policy.growth_actions,
            }
        else:
            mapping = {
                "HEURISTIC_G20_DEV": (source.dev_g20_learn_neutral, True),
                "NO_GROWTH": (source.neutral, False),
                "STATIC475_MATCHED": (source.neutral, False),
            }
            if condition not in mapping:
                raise ValueError(f"unknown Phase 4.75 condition {condition}")
            genome, growth = mapping[condition]
            if condition == "STATIC475_MATCHED":
                if static_target is None:
                    raise RuntimeError("static match requires paired target")
                initial_width = nearest_static_width(
                    int(spec["input_features"]), int(spec["classes"]), static_target
                )
            payload = run_heuristic_lifetime(
                genome=genome,
                data=self.base.data(family),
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
            "schema_version": "4.75.0",
            "record_key": key,
            "experiment": "P475_FROZEN_EVALUATION",
            "condition": condition,
            "source_seed": source_seed,
            "evaluation_seed": evaluation_seed,
            "controller_freeze_sha256": frozen["freeze_sha256"],
            "controller_updated": False,
            "policy_audit": policy_audit,
            **payload,
        }
        if condition == "STATIC475_MATCHED":
            row["matched_target_parameters"] = static_target
            row["matched_parameter_error"] = int(payload["detail"]["parameters_final"]) - int(
                cast(int, static_target)
            )
        append_jsonl(path, row)
        completed.add(key)
        return row

    def _policy(
        self,
        bundle: ControllerBundle,
        family: str,
        spec: dict[str, Any],
        *,
        allow_prune: bool = True,
    ) -> ConstrainedTwoStagePolicy:
        config = self.config["controller"]
        return ConstrainedTwoStagePolicy(
            bundle,
            family=family,
            input_features=int(spec["input_features"]),
            classes=int(spec["classes"]),
            tasks=int(spec["task_groups"]),
            margin=float(config["margin"]),
            uncertainty_beta=float(config["uncertainty_beta"]),
            minimum_samples_per_action=int(config["minimum_samples_per_action"]),
            minimum_prune_safe_probability_lcb=float(config["minimum_prune_safe_probability_lcb"]),
            support_tolerance_fraction=float(config["support_tolerance_fraction"]),
            maximum_growth_actions=self._growth_budget(family),
            maximum_compute_pressure=self._compute_envelope(family),
            allow_prune=allow_prune,
        )

    def _fit_and_freeze(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        output = self.artifacts / "discovery"
        forest = ActionForestModel.fit(rows, self.config["controller"])
        calibrator = PruneSafetyCalibrator.fit(
            rows,
            maximum_damage=float(self.config["structure"]["maximum_prune_damage"]),
        )
        bundle = ControllerBundle(forest, calibrator)
        joblib.dump(bundle, output / "controller.joblib", compress=3)
        write_json(
            output / "controller_audit.json",
            {
                "schema_version": "4.75.0",
                "model_type": "two_stage_calibrated_prune_extra_trees_lcb",
                "forest": forest.audit_dict(),
                "prune_calibrator": calibrator.to_dict(),
                "cost_envelopes": {
                    "growth": self.config["controller"]["maximum_growth_actions_by_family"],
                    "compute": self.config["controller"]["maximum_compute_pressure_by_family"],
                },
            },
        )
        diagnostics = grouped_diagnostics(
            rows,
            self.config["controller"],
            int(self.config["discovery"]["grouped_folds"]),
        )
        write_json(output / "grouped_diagnostics.json", diagnostics)
        payload: dict[str, Any] = {
            "schema_version": "4.75.0",
            "status": "CONTROLLER_FROZEN",
            "created_at_unix": time.time(),
            "controller_sha256": sha256_file(output / "controller.joblib"),
            "controller_audit_sha256": sha256_file(output / "controller_audit.json"),
            "transitions_sha256": sha256_file(output / "transitions.jsonl"),
            "diagnostics_sha256": sha256_file(output / "grouped_diagnostics.json"),
            "preregistration_freeze_sha256": read_json(
                self.artifacts / "preregistration_freeze.json"
            )["freeze_sha256"],
            "coverage": coverage(rows, self.config["discovery"]),
            "allow_updates_after_freeze": False,
            "official_test_used": False,
            "validation_used": False,
        }
        payload["freeze_sha256"] = canonical_sha256(payload)
        write_json(output / "controller_freeze.json", payload)
        return payload

    def _load_bundle(self) -> tuple[ControllerBundle, dict[str, Any]]:
        self.verify_preregistration()
        output = self.artifacts / "discovery"
        frozen = read_json(output / "controller_freeze.json")
        content = {key: value for key, value in frozen.items() if key != "freeze_sha256"}
        if canonical_sha256(content) != frozen["freeze_sha256"]:
            raise RuntimeError("Phase 4.75 controller freeze changed")
        if sha256_file(output / "controller.joblib") != frozen["controller_sha256"]:
            raise RuntimeError("Phase 4.75 controller file hash mismatch")
        bundle = cast(ControllerBundle, joblib.load(output / "controller.joblib"))
        if bundle.forest.feature_names != FEATURE_NAMES:
            raise RuntimeError("Phase 4.75 feature contract changed")
        return bundle, frozen

    def _intervention(self, seed: int, family: str) -> str:
        families = [str(value) for value in self.config["discovery"]["families"]]
        values = [str(value) for value in self.config["discovery"]["balanced_interventions"]]
        return values[(seed + families.index(family)) % len(values)]

    def _growth_budget(self, family: str) -> int:
        return int(self.config["controller"]["maximum_growth_actions_by_family"][family])

    def _compute_envelope(self, family: str) -> float:
        return float(self.config["controller"]["maximum_compute_pressure_by_family"][family])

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
        paths = dict(self.base._input_hashes())
        provenance = self.config["provenance"]
        for key in (
            "phase47_preregistration",
            "phase47_controller",
            "phase47_controller_freeze",
            "phase47_transitions",
            "phase47_final_freeze",
        ):
            paths[key] = sha256_file((self.project / str(provenance[key])).resolve())
        return paths


def load_campaign(project: Path, config_path: Path | None = None) -> Phase475Campaign:
    path = config_path or project / "configs" / "canonical.yaml"
    config = _load_yaml(path)
    requested = str(config["runtime"]["requested_device"])
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Phase 4.75 requires CUDA")
    torch.set_num_threads(int(config["runtime"]["cpu_threads_per_worker"]))
    torch.use_deterministic_algorithms(bool(config["runtime"]["deterministic"]), warn_only=False)
    return Phase475Campaign(project, path, torch.device(requested))


def _load_yaml(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], OmegaConf.to_container(OmegaConf.load(path), resolve=True))


def _finite(row: dict[str, Any]) -> bool:
    return all(
        math.isfinite(float(row["metrics"][key]))
        for key in ("performance", "adaptation", "retention", "scalar_control")
    )

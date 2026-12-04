"""Orquestación reanudable de Phase 4.86."""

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
from neurodev_phase47.runtime import _functional_redundancy_proxy, run_policy_lifetime47
from neurodev_phase475.controller import ControllerBundle
from neurodev_phase485.campaign import Phase485Campaign as FrozenPhase485Campaign
from neurodev_phase485.controller import FittedQModel, RLControllerBundle
from omegaconf import OmegaConf

from neurodev_phase486.controller import ControllerGenome, RouteDecision
from neurodev_phase486.data import IDXTrainReserved


class Phase486Campaign(FrozenPhase485Campaign):
    def __init__(self, project: Path, config_path: Path, device: torch.device) -> None:
        super().__init__(project, config_path, device)
        provenance = self.config["provenance"]
        self.phase485_root = (self.project / str(provenance["phase485_root"])).resolve()
        self.p485 = FrozenPhase485Campaign(
            self.phase485_root,
            self.phase485_root / "configs" / "canonical.yaml",
            device,
        )
        self._mnist: IDXTrainReserved | None = None

    def preregister(self) -> dict[str, Any]:
        path = self.artifacts / "preregistration_freeze.json"
        if path.exists():
            frozen = read_json(path)
            self.verify_preregistration(frozen)
            return frozen
        tracked = self._tracked_files()
        payload: dict[str, Any] = {
            "schema_version": "4.86.0",
            "status": "PREREGISTERED_FROZEN_NOT_RUN",
            "created_at_unix": time.time(),
            "config_sha256": sha256_file(self.config_path),
            "protocol_sha256": sha256_file(self.project / "docs" / "PROTOCOL.md"),
            "phase486_tree_sha256": tree_sha256(self.project, tracked),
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
            raise RuntimeError("Phase 4.86 preregistration content changed")
        if sha256_file(self.config_path) != frozen["config_sha256"]:
            raise RuntimeError("Phase 4.86 config changed after preregistration")
        tracked = [self.project / str(item) for item in frozen["tracked_files"]]
        current_tree = tree_sha256(self.project, tracked)
        if current_tree != frozen["phase486_tree_sha256"]:
            amendment = read_json(self.artifacts / "amendments" / "AMENDMENT_FREEZE.json")
            amendment_content = {
                key: value for key, value in amendment.items() if key != "freeze_sha256"
            }
            if canonical_sha256(amendment_content) != amendment["freeze_sha256"]:
                raise RuntimeError("Phase 4.86 amendment content changed")
            if amendment["preregistration_freeze_sha256"] != frozen["freeze_sha256"]:
                raise RuntimeError("Phase 4.86 amendment does not reference preregistration")
            if amendment["amended_tree_sha256"] != current_tree:
                raise RuntimeError("Phase 4.86 code changed after amendment")
        if self._input_hashes() != frozen["input_hashes"]:
            raise RuntimeError("a frozen Phase 4.86 input changed")

    def run_pilot(self) -> dict[str, Any]:
        self.verify_preregistration()
        output = self.artifacts / f"pilot_{int(self.config['pilot_seed'])}"
        summary_path = output / "summary.json"
        if summary_path.exists():
            return read_json(summary_path)
        selector, selective, selected_rows = self._fit_controller_genome()
        family = "fashion_meta"
        spec = self.family_spec(family)
        source = self.base.sources()[int(self.config["source_seeds"][0])]
        scenario = self.base.scenario(int(self.config["pilot_seed"]), family)
        route = selector.route(family, "g20_learning")
        policy = self._candidate_policy(
            route,
            selective,
            self.p485._load_controllers()[0],
            self.p485._load_controllers()[1],
            self.p475._load_bundle()[0],
            self.p48._load_controllers()[0],
            family,
            spec,
            source.dev_neutral_learn_g20,
            "g20_learning",
            scenario.streams.structure,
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
            initial_width=int(self.config["model"]["initial_width"]),
            policy=policy,
        )
        summary = {
            "schema_version": "4.86.0",
            "status": "PILOT_PASSED",
            "lives": 1,
            "finite": _finite(payload),
            "all_feasible": bool(payload["metrics"]["feasible"]),
            "selected_replay_transitions": len(selected_rows),
            "route": _route_dict(route),
            "mnist_evidence": self._mnist_data().evidence,
            "official_test_used": False,
            "validation_used": False,
        }
        if not summary["finite"] or not summary["all_feasible"]:
            summary["status"] = "PILOT_FAILED"
        write_json(summary_path, summary)
        return summary

    def train_controller_genome(self) -> dict[str, Any]:
        self.verify_preregistration()
        pilot = read_json(
            self.artifacts / f"pilot_{int(self.config['pilot_seed'])}" / "summary.json"
        )
        if pilot["status"] != "PILOT_PASSED":
            raise RuntimeError("Phase 4.86 training requires a passed pilot")
        output = self.artifacts / "controller_genome"
        summary_path = output / "summary.json"
        if (output / "controller_freeze.json").exists():
            return read_json(summary_path)
        selector, selective, rows = self._fit_controller_genome()
        output.mkdir(parents=True, exist_ok=True)
        joblib.dump(selective, output / "selective_controller.joblib", compress=3)
        write_json(output / "controller_genome.json", selector.audit_dict())
        for row in rows:
            append_jsonl(output / "selective_transitions.jsonl", row)
        counts = {
            action.value: sum(str(row["action"]) == action.value for row in rows)
            for action in StructuralAction
        }
        replay_config = self.config["selective_replay"]
        checks = {
            "minimum_total": len(rows) >= int(replay_config["minimum_total_transitions"]),
            "minimum_actions": all(
                counts[str(action)] >= int(minimum)
                for action, minimum in replay_config["minimum_action_counts"].items()
            ),
            "finite": all(math.isfinite(float(row["reward"])) for row in rows),
            "origins_declared": all(
                str(row["origin"])
                in {str(replay_config["inherited_origin"]), "P485_CURRICULUM_ON_POLICY"}
                for row in rows
            ),
        }
        freeze: dict[str, Any] = {
            "schema_version": "4.86.0",
            "status": "CONTROLLER_GENOME_FROZEN",
            "created_at_unix": time.time(),
            "controller_genome_sha256": sha256_file(output / "controller_genome.json"),
            "selective_controller_sha256": sha256_file(output / "selective_controller.joblib"),
            "selective_transitions_sha256": sha256_file(output / "selective_transitions.jsonl"),
            "selected_dataset_sha256": canonical_sha256(rows),
            "preregistration_freeze_sha256": read_json(
                self.artifacts / "preregistration_freeze.json"
            )["freeze_sha256"],
            "coverage_checks": checks,
            "allow_updates_after_freeze": False,
            "official_test_used": False,
            "validation_used": False,
        }
        if not all(checks.values()):
            raise RuntimeError(f"selective replay coverage failed: {checks}")
        freeze["freeze_sha256"] = canonical_sha256(freeze)
        write_json(output / "controller_freeze.json", freeze)
        routes = selector.audit_dict()["routes"]
        summary = {
            "schema_version": "4.86.0",
            "status": "CONTROLLER_GENOME_FROZEN",
            "selective_transitions": len(rows),
            "action_counts": counts,
            "routes": routes,
            "coverage_checks": checks,
            "controller_freeze_sha256": freeze["freeze_sha256"],
            "official_test_used": False,
            "validation_used": False,
        }
        write_json(summary_path, summary)
        return summary

    def run_evaluation_shard(self, shard_index: int, shard_count: int) -> dict[str, Any]:
        if not 0 <= shard_index < shard_count:
            raise ValueError("invalid shard index")
        selector, selective, frozen = self._load_learned()
        final485, offline485, frozen485 = self.p485._load_controllers()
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
                if condition == "STATIC86_MATCHED" and target is None:
                    deferred_static = True
                    continue
                row = self._evaluation_life486(
                    condition,
                    source,
                    source_seed,
                    seed,
                    family,
                    spec,
                    scenario,
                    selector,
                    selective,
                    final485,
                    offline485,
                    bundle475,
                    bundle48,
                    frozen,
                    frozen485,
                    frozen475,
                    frozen48,
                    completed,
                    path,
                    static_target=target,
                )
                if condition == "PORTFOLIO86_G20":
                    target = int(row["detail"]["parameters_final"])
            if deferred_static:
                if target is None:
                    raise RuntimeError("counterbalanced evaluation never ran main condition")
                self._evaluation_life486(
                    "STATIC86_MATCHED",
                    source,
                    source_seed,
                    seed,
                    family,
                    spec,
                    scenario,
                    selector,
                    selective,
                    final485,
                    offline485,
                    bundle475,
                    bundle48,
                    frozen,
                    frozen485,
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
            "schema_version": "4.86.0",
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
        _, _, frozen = self._load_learned()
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
            "schema_version": "4.86.0",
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
        selector, selective, frozen = self._load_learned()
        final485, offline485, _ = self.p485._load_controllers()
        bundle475, _ = self.p475._load_bundle()
        bundle48, _, _ = self.p48._load_controllers()
        canonical = self.artifacts / "canonical"
        path = canonical / "pruning_probe.json"
        if path.exists():
            return read_json(path)
        transitions = read_jsonl(
            self.artifacts / "controller_genome" / "selective_transitions.jsonl"
        )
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
        route = selector.route(family, "g20_learning")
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
                            birth_id=f"p486-probe-{seed}-{width}-{branch}",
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
                    policy = self._candidate_policy(
                        route,
                        selective,
                        final485,
                        offline485,
                        bundle475,
                        bundle48,
                        family,
                        spec,
                        source.dev_neutral_learn_g20,
                        "g20_learning",
                        scenario.streams.structure,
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
                            "probe_key": f"P486-PRUNE:{seed}:{width}:{branch}",
                            "seed": seed,
                            "width": width,
                            "branch_type": branch,
                            "redundancy": redundancy,
                            "selected_action": action.value,
                            "accepted": action is StructuralAction.PRUNE and outcome.committed,
                            "damage": outcome.damage,
                            "reason": outcome.reason,
                            "route": _route_dict(route),
                        }
                    )
        payload = {
            "schema_version": "4.86.0",
            "status": "COMPLETED",
            "controller_freeze_sha256": frozen["freeze_sha256"],
            "controller_updated": False,
            "rows": rows,
            "rows_sha256": canonical_sha256(rows),
        }
        write_json(path, payload)
        return payload

    def data(self, family: str) -> TaskData:
        if family == "mnist_holdout":
            return cast(TaskData, self._mnist_data())
        return super().data(family)

    def _mnist_data(self) -> IDXTrainReserved:
        if self._mnist is None:
            provenance = self.config["provenance"]
            self._mnist = IDXTrainReserved(
                (self.project / str(provenance["mnist_train_images"])).resolve(),
                (self.project / str(provenance["mnist_train_labels"])).resolve(),
                name="MNIST",
                split_seed=486080,
            )
        return self._mnist

    def _fit_controller_genome(
        self,
    ) -> tuple[ControllerGenome, RLControllerBundle, list[dict[str, Any]]]:
        development = read_jsonl(
            (self.project / str(self.config["controller_genome"]["development_source"])).resolve()
        )
        families = {
            str(name): cast(dict[str, Any], spec) for name, spec in self.config["families"].items()
        }
        selector = ControllerGenome.fit(
            development,
            families,
            cast(dict[str, Any], self.config["controller_genome"]),
            [str(value) for value in self.config["evaluation"]["families"]],
        )
        replay = cast(dict[str, Any], self.config["selective_replay"])
        raw = read_jsonl((self.project / str(replay["source"])).resolve())
        accepted = {str(value) for value in replay["accepted_online_families"]}
        inherited = str(replay["inherited_origin"])
        selected = [
            row
            for row in raw
            if str(row["origin"]) == inherited
            or (
                str(row["origin"]) == "P485_CURRICULUM_ON_POLICY" and str(row["family"]) in accepted
            )
        ]
        q = FittedQModel.fit(selected, cast(dict[str, Any], self.config["rl"]))
        teacher = self.p475._load_bundle()[0]
        return selector, RLControllerBundle(q, teacher.prune, teacher), selected

    def _load_learned(self) -> tuple[ControllerGenome, RLControllerBundle, dict[str, Any]]:
        self.verify_preregistration()
        output = self.artifacts / "controller_genome"
        frozen = read_json(output / "controller_freeze.json")
        content = {key: value for key, value in frozen.items() if key != "freeze_sha256"}
        if canonical_sha256(content) != frozen["freeze_sha256"]:
            raise RuntimeError("Phase 4.86 controller freeze changed")
        pairs = (
            ("controller_genome.json", "controller_genome_sha256"),
            ("selective_controller.joblib", "selective_controller_sha256"),
            ("selective_transitions.jsonl", "selective_transitions_sha256"),
        )
        for name, key in pairs:
            if sha256_file(output / name) != frozen[key]:
                raise RuntimeError(f"Phase 4.86 {name} hash mismatch")
        selector = ControllerGenome.from_dict(read_json(output / "controller_genome.json"))
        selective = cast(RLControllerBundle, joblib.load(output / "selective_controller.joblib"))
        return selector, selective, frozen

    def _candidate_policy(
        self,
        route: RouteDecision,
        selective: RLControllerBundle,
        final485: RLControllerBundle,
        offline485: RLControllerBundle,
        bundle475: ControllerBundle,
        bundle48: Any,
        family: str,
        spec: dict[str, Any],
        genome: TypedGenome,
        profile: str,
        seed: int,
    ) -> Any:
        del selective, profile
        if route.candidate in {"P485_FINAL", "P485_OFFLINE"}:
            bundle = final485 if route.candidate == "P485_FINAL" else offline485
            return self._policy(bundle, family, spec, genome, "g20_learning", seed=seed)
        if route.candidate == "P48":
            budget_family = "kmnist_holdout" if family == "mnist_holdout" else family
            return self.p48._policy(bundle48, budget_family, spec, seed=seed)
        if route.candidate == "P475":
            aliases = self.config["evaluation"].get("phase475_budget_aliases", {})
            return self.p475._policy(bundle475, str(aliases.get(family, family)), spec)
        raise ValueError(f"unknown controller allele {route.candidate}")

    def _evaluation_life486(
        self,
        condition: str,
        source: SourceGenomes,
        source_seed: int,
        evaluation_seed: int,
        family: str,
        spec: dict[str, Any],
        scenario: Any,
        selector: ControllerGenome,
        selective: RLControllerBundle,
        final485: RLControllerBundle,
        offline485: RLControllerBundle,
        bundle475: ControllerBundle,
        bundle48: Any,
        frozen: dict[str, Any],
        frozen485: dict[str, Any],
        frozen475: dict[str, Any],
        frozen48: dict[str, Any],
        completed: set[str],
        path: Path,
        *,
        static_target: int | None,
    ) -> dict[str, Any]:
        key = f"EVALUATION:{family}:{source_seed}:{evaluation_seed}:{condition}"
        if key in completed:
            return next(row for row in read_jsonl(path) if row["record_key"] == key)
        initial_width = int(self.config["model"]["initial_width"])
        audit: dict[str, Any] | None = None
        if condition in {
            "PORTFOLIO86_G20",
            "PORTFOLIO86_NEUTRAL",
            "SELECTIVE86_G20",
            "P485_FINAL_G20",
            "P485_OFFLINE_G20",
            "RL48_G20",
            "P475_G20",
            "P475_NEUTRAL",
        }:
            profile = (
                "neutral"
                if condition in {"PORTFOLIO86_NEUTRAL", "P475_NEUTRAL"}
                else "g20_learning"
            )
            genome = self._genome(source, profile)
            route: RouteDecision | None = None
            if condition.startswith("PORTFOLIO86"):
                route = selector.route(family, profile)
                policy = self._candidate_policy(
                    route,
                    selective,
                    final485,
                    offline485,
                    bundle475,
                    bundle48,
                    family,
                    spec,
                    genome,
                    profile,
                    scenario.streams.structure,
                )
            elif condition == "SELECTIVE86_G20":
                policy = self._policy(
                    selective, family, spec, genome, profile, seed=scenario.streams.structure
                )
            elif condition == "P485_FINAL_G20":
                policy = self._policy(
                    final485, family, spec, genome, profile, seed=scenario.streams.structure
                )
            elif condition == "P485_OFFLINE_G20":
                policy = self._policy(
                    offline485, family, spec, genome, profile, seed=scenario.streams.structure
                )
            elif condition == "RL48_G20":
                budget_family = "kmnist_holdout" if family == "mnist_holdout" else family
                policy = self.p48._policy(
                    bundle48, budget_family, spec, seed=scenario.streams.structure
                )
            else:
                aliases = self.config["evaluation"].get("phase475_budget_aliases", {})
                policy = self.p475._policy(bundle475, str(aliases.get(family, family)), spec)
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
            audit = {
                **policy.audit_dict(),
                "genome_profile": profile,
                "route": _route_dict(route) if route is not None else None,
                "controller_freezes": {
                    "p486": frozen["freeze_sha256"],
                    "p485": frozen485["freeze_sha256"],
                    "p475": frozen475["freeze_sha256"],
                    "p48": frozen48["freeze_sha256"],
                },
            }
        else:
            mapping = {
                "HEURISTIC_G20_DEV": (source.dev_g20_learn_neutral, True),
                "NO_GROWTH_G20_LEARN": (source.dev_neutral_learn_g20, False),
                "STATIC86_MATCHED": (source.dev_neutral_learn_g20, False),
            }
            if condition not in mapping:
                raise ValueError(f"unknown Phase 4.86 condition {condition}")
            genome, growth = mapping[condition]
            if condition == "STATIC86_MATCHED":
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
            "schema_version": "4.86.0",
            "record_key": key,
            "experiment": "P486_FROZEN_EVALUATION",
            "condition": condition,
            "source_seed": source_seed,
            "evaluation_seed": evaluation_seed,
            "controller_freeze_sha256": frozen["freeze_sha256"],
            "controller_updated": False,
            "policy_audit": audit,
            **payload,
        }
        if condition == "STATIC86_MATCHED":
            row["matched_target_parameters"] = static_target
            row["matched_parameter_error"] = int(payload["detail"]["parameters_final"]) - int(
                cast(int, static_target)
            )
        append_jsonl(path, row)
        completed.add(key)
        return row

    def _input_hashes(self) -> dict[str, str]:
        hashes = super()._input_hashes()
        provenance = self.config["provenance"]
        for key in (
            "phase485_preregistration",
            "phase485_controller",
            "phase485_offline_controller",
            "phase485_controller_freeze",
            "phase485_transitions",
            "phase485_evaluation",
            "phase485_final_freeze",
            "mnist_train_images",
            "mnist_train_labels",
        ):
            hashes[key] = sha256_file((self.project / str(provenance[key])).resolve())
        return hashes


def load_campaign(project: Path, config_path: Path | None = None) -> Phase486Campaign:
    path = config_path or project / "configs" / "canonical.yaml"
    config = _load_yaml(path)
    requested = str(config["runtime"]["requested_device"])
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Phase 4.86 requires CUDA")
    torch.set_num_threads(int(config["runtime"]["cpu_threads_per_worker"]))
    torch.use_deterministic_algorithms(bool(config["runtime"]["deterministic"]), warn_only=False)
    return Phase486Campaign(project, path, torch.device(requested))


def _load_yaml(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], OmegaConf.to_container(OmegaConf.load(path), resolve=True))


def _route_dict(route: RouteDecision | None) -> dict[str, Any] | None:
    if route is None:
        return None
    return {
        "family": route.family,
        "profile": route.profile,
        "candidate": route.candidate,
        "development_seen": route.development_seen,
        "donor_families": list(route.donor_families),
        "effective_families": route.effective_families,
        "risk_adjusted_gain": route.risk_adjusted_gain,
        "reason": route.reason,
    }


def _finite(row: dict[str, Any]) -> bool:
    return all(
        math.isfinite(float(row["metrics"][key]))
        for key in ("performance", "adaptation", "retention", "scalar_control")
    )

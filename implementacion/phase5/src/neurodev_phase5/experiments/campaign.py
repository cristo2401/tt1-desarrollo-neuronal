"""Orquestador reanudable, con freeze previo, para Phase 5 aprendida."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import random
import socket
import time
from dataclasses import fields
from pathlib import Path
from typing import Any, cast

import torch
from omegaconf import OmegaConf

from neurodev_phase5.experiments.cifar_continual import (
    CIFARCondition,
    CIFARTrainingConfig,
    CIFARTrainOnly,
    run_cifar_lifetime,
)
from neurodev_phase5.experiments.evolution import EvolutionConfig, evolve_genome
from neurodev_phase5.experiments.structural_lifetime import (
    StructuralTrainingConfig,
    run_reinitialized_anatomy,
    run_structural_lifetime,
    trial_score_table,
)
from neurodev_phase5.genome.decoder import decode_genome_v2
from neurodev_phase5.genome.representation import GenomeV2, neutral_genome_v2
from neurodev_phase5.modules.primitives import ModuleKind


class Phase5Campaign:
    def __init__(self, project: Path, config_path: Path, device: torch.device) -> None:
        self.project = project.resolve()
        self.config_path = config_path.resolve()
        loaded = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
        if not isinstance(loaded, dict):
            raise TypeError("campaign config must be a mapping")
        self.config = cast(dict[str, Any], loaded)
        self.device = device
        self.artifacts = self.project / "artifacts" / "learned_campaign"
        self.discovery = self.artifacts / str(self.config["discovery"]["revision"])

    def run_discovery(self) -> dict[str, Any]:
        output = self.discovery
        summary_path = output / "summary.json"
        if summary_path.exists():
            return _read_json(summary_path)
        structural = _dataclass_from_mapping(
            StructuralTrainingConfig, self.config["structural"]
        )
        founder = neutral_genome_v2("p5-discovery-neutral", "p5-evo-lineage")
        rows: list[dict[str, float | int | str | bool]] = []
        for seed_value in self.config["discovery"]["seeds"]:
            seed = int(seed_value)
            seed_rows = trial_score_table(founder, structural, self.device, seed=seed)
            _write_json(output / f"trial_scores_{seed}.json", seed_rows)
            rows.extend(seed_rows)
        _write_json(output / "trial_scores_all.json", rows)
        evolution_config = _dataclass_from_mapping(EvolutionConfig, self.config["evolution"])
        evolution = evolve_genome(
            rows,
            evolution_config,
            seed=int(self.config["evolution"]["seed"]),
        )
        _write_json(output / "evolution.json", evolution)
        _write_json(output / "evolved_genome.json", evolution["winner"])
        summary: dict[str, Any] = {
            "schema_version": "5.0.0",
            "status": "DISCOVERY_COMPLETED_EVO_ONLY",
            "trial_rows": len(rows),
            "evolution_evaluations": evolution["evaluations"],
            "winner_fitness": evolution["winner_fitness"],
            "founder_fitness": evolution["founder_fitness"],
            "winner_selection": evolution["winner_selection"],
            "founder_selection": evolution["founder_selection"],
            "meta_or_test_used": False,
            "official_test_used": False,
        }
        _write_json(summary_path, summary)
        return summary

    def run_pilot(self) -> dict[str, Any]:
        output = self.artifacts / str(self.config["pilot"]["revision"])
        path = output / "summary.json"
        if path.exists():
            return _read_json(path)
        genome = self._evolved_genome()
        structural_config = _dataclass_from_mapping(
            StructuralTrainingConfig, self.config["structural"]
        )
        pilot_structural = run_structural_lifetime(
            "local",
            genome,
            structural_config,
            self.device,
            seed=50991,
            variant_offset=50,
        )
        data = self._cifar_data("cifar10")
        cifar_config = _dataclass_from_mapping(CIFARTrainingConfig, self.config["cifar10"])
        pilot_config = CIFARTrainingConfig(
            **{
                **{field.name: getattr(cifar_config, field.name) for field in fields(cifar_config)},
                "steps_per_task": min(80, cifar_config.steps_per_task),
                "evaluation_per_class": min(50, cifar_config.evaluation_per_class),
            }
        )
        pilot_cifar = run_cifar_lifetime(
            data,
            CIFARCondition.HETERO_CONTEXT_ROUTE,
            pilot_config,
            self.device,
            seed=50992,
            order_seed=int(self.config["cifar10"]["order_seed"]),
        )
        summary = {
            "schema_version": "5.0.0",
            "status": "PILOT_PASSED"
            if pilot_structural["finite"] and pilot_cifar["finite"]
            else "PILOT_FAILED",
            "structural": pilot_structural,
            "cifar10": pilot_cifar,
            "official_test_used": False,
        }
        _write_json(path, summary)
        return summary

    def preregister(self) -> dict[str, Any]:
        discovery = _read_json(self.discovery / "summary.json")
        pilot = _read_json(
            self.artifacts / str(self.config["pilot"]["revision"]) / "summary.json"
        )
        if (
            discovery["status"] != "DISCOVERY_COMPLETED_EVO_ONLY"
            or pilot["status"] != "PILOT_PASSED"
        ):
            raise RuntimeError("passed discovery and pilot are required before freeze")
        path = self.artifacts / "preregistration_freeze.json"
        if path.exists():
            frozen = _read_json(path)
            self.verify_preregistration(frozen)
            return frozen
        tracked = self._tracked_files()
        payload: dict[str, Any] = {
            "schema_version": "5.0.0",
            "status": "PREREGISTERED_FROZEN_NOT_RUN",
            "created_at_unix": time.time(),
            "config_sha256": _sha256_file(self.config_path),
            "protocol_sha256": _sha256_file(self.project / "docs" / "TRAINED_PROTOCOL.md"),
            "tracked_files": [str(path.relative_to(self.project)) for path in tracked],
            "source_tree_sha256": _tree_sha256(tracked),
            "input_hashes": self._input_hashes(),
            "evolved_genome_sha256": _sha256_file(
                self.discovery / "evolved_genome.json"
            ),
            "official_test_used": False,
            "test_feedback_allowed": False,
        }
        payload["freeze_sha256"] = _canonical_sha256(payload)
        _write_json(path, payload)
        return payload

    def verify_preregistration(self, frozen: dict[str, Any] | None = None) -> None:
        payload = frozen or _read_json(self.artifacts / "preregistration_freeze.json")
        content = {key: value for key, value in payload.items() if key != "freeze_sha256"}
        if _canonical_sha256(content) != payload["freeze_sha256"]:
            raise RuntimeError("preregistration content changed")
        if _sha256_file(self.config_path) != payload["config_sha256"]:
            raise RuntimeError("canonical config changed after freeze")
        tracked = [self.project / str(item) for item in payload["tracked_files"]]
        if _tree_sha256(tracked) != payload["source_tree_sha256"]:
            raise RuntimeError("tracked source/protocol changed after freeze")
        if self._input_hashes() != payload["input_hashes"]:
            raise RuntimeError("frozen Phase 5 input changed")

    def run_structural_shard(self, shard_index: int, shard_count: int) -> dict[str, Any]:
        self.verify_preregistration()
        output = self.artifacts / "canonical" / "structural" / "shards"
        path = output / f"lives_shard_{shard_index:02d}.jsonl"
        completed = {str(row["record_key"]) for row in _read_jsonl(path)}
        structural = self.config["structural"]
        config = _dataclass_from_mapping(StructuralTrainingConfig, structural)
        genomes = {
            "EVOLVED": self._evolved_genome(),
            "NEUTRAL": neutral_genome_v2("p5-neutral-control", "p5-control"),
            "RANDOM": _random_control_genome(50_711),
        }
        cells: list[tuple[str, str, int]] = []
        for genome_name in ("EVOLVED", "NEUTRAL", "RANDOM"):
            seeds = (
                structural["canonical_seeds"]
                if genome_name == "EVOLVED"
                else structural["ablation_seeds"]
            )
            cells.extend(
                (genome_name, str(history), int(seed))
                for history in structural["histories"]
                for seed in seeds
            )
        assigned = [cell for index, cell in enumerate(cells) if index % shard_count == shard_index]
        for genome_name, history, seed in assigned:
            key = f"P5-STRUCT:{history}:{genomes[genome_name].genome_id}:{seed}"
            if key in completed:
                continue
            row = run_structural_lifetime(
                history,
                genomes[genome_name],
                config,
                self.device,
                seed=seed,
                variant_offset=int(structural["variant_offset"]),
            )
            row["genome_condition"] = genome_name
            _append_jsonl(path, row)
            completed.add(key)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        rows = _read_jsonl(path)
        summary = {
            "status": "SHARD_COMPLETED",
            "shard_index": shard_index,
            "shard_count": shard_count,
            "assigned": len(assigned),
            "lives": len(rows),
            "records_sha256": _canonical_sha256(rows),
        }
        _write_json(output / f"summary_shard_{shard_index:02d}.json", summary)
        return summary

    def merge_structural(self, shard_count: int) -> dict[str, Any]:
        self.verify_preregistration()
        directory = self.artifacts / "canonical" / "structural"
        return self._merge_shards(directory, shard_count, expected=33)

    def run_reinitialization_shard(
        self, shard_index: int, shard_count: int
    ) -> dict[str, Any]:
        self.verify_preregistration()
        structural_rows = _read_jsonl(
            self.artifacts / "canonical" / "structural" / "lives.jsonl"
        )
        if not structural_rows:
            raise RuntimeError("merge structural lives before reinitialization")
        output = self.artifacts / "canonical" / "reinitialization" / "shards"
        path = output / f"lives_shard_{shard_index:02d}.jsonl"
        completed = {str(row["record_key"]) for row in _read_jsonl(path)}
        section = self.config["reinitialization"]
        cells = [
            (str(origin), str(target), int(seed))
            for origin in section["origins"]
            for target in section["targets"]
            for seed in section["seeds"]
        ]
        assigned = [cell for index, cell in enumerate(cells) if index % shard_count == shard_index]
        config = _dataclass_from_mapping(
            StructuralTrainingConfig, self.config["structural"]
        )
        for origin, target, seed in assigned:
            key = f"P5-REINIT:{origin}:{target}:{seed}"
            if key in completed:
                continue
            source = next(
                row
                for row in structural_rows
                if row["genome_condition"] == "EVOLVED"
                and row["history"] == origin
                and int(row["seed"]) == seed
            )
            kinds = tuple(ModuleKind(str(value)) for value in source["selected_kinds"])
            row = run_reinitialized_anatomy(
                origin,
                target,
                kinds,
                config,
                self.device,
                seed=seed,
                training_steps=int(section["training_steps"]),
            )
            _append_jsonl(path, row)
            completed.add(key)
        rows = _read_jsonl(path)
        summary = {
            "status": "SHARD_COMPLETED",
            "shard_index": shard_index,
            "shard_count": shard_count,
            "assigned": len(assigned),
            "lives": len(rows),
            "records_sha256": _canonical_sha256(rows),
        }
        _write_json(output / f"summary_shard_{shard_index:02d}.json", summary)
        return summary

    def merge_reinitialization(self, shard_count: int) -> dict[str, Any]:
        self.verify_preregistration()
        expected = (
            len(self.config["reinitialization"]["origins"])
            * len(self.config["reinitialization"]["targets"])
            * len(self.config["reinitialization"]["seeds"])
        )
        directory = self.artifacts / "canonical" / "reinitialization"
        return self._merge_shards(directory, shard_count, expected=expected)

    def run_cifar_shard(
        self, dataset: str, shard_index: int, shard_count: int
    ) -> dict[str, Any]:
        self.verify_preregistration()
        if dataset not in {"cifar10", "cifar100"}:
            raise ValueError("unknown CIFAR campaign")
        output = self.artifacts / "canonical" / dataset / "shards"
        path = output / f"lives_shard_{shard_index:02d}.jsonl"
        completed = {str(row["record_key"]) for row in _read_jsonl(path)}
        base_config = _dataclass_from_mapping(CIFARTrainingConfig, self.config[dataset])
        evolved_temperature = decode_genome_v2(self._evolved_genome()).routing.temperature
        conditions = [CIFARCondition(str(value)) for value in self.config["cifar_conditions"]]
        cells = [
            (condition, int(seed))
            for condition in conditions
            for seed in self.config[dataset]["seeds"]
        ]
        assigned = [cell for index, cell in enumerate(cells) if index % shard_count == shard_index]
        data = self._cifar_data(dataset)
        for condition, seed in assigned:
            key = f"P5-CIFAR:{dataset}:{condition.value}:{seed}"
            if key in completed:
                continue
            route_temperature = (
                evolved_temperature
                if condition is CIFARCondition.P5_FULL_EVOLVED
                else base_config.route_temperature
            )
            config = CIFARTrainingConfig(
                **{
                    **{
                        field.name: getattr(base_config, field.name)
                        for field in fields(base_config)
                    },
                    "route_temperature": route_temperature,
                }
            )
            row = run_cifar_lifetime(
                data,
                condition,
                config,
                self.device,
                seed=seed,
                order_seed=int(self.config[dataset]["order_seed"]),
            )
            row["data_evidence"] = data.evidence
            row["evolved_genome_hash"] = (
                self._evolved_genome().genome_hash
                if condition is CIFARCondition.P5_FULL_EVOLVED
                else None
            )
            _append_jsonl(path, row)
            completed.add(key)
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        rows = _read_jsonl(path)
        summary = {
            "status": "SHARD_COMPLETED",
            "dataset": dataset,
            "shard_index": shard_index,
            "shard_count": shard_count,
            "assigned": len(assigned),
            "lives": len(rows),
            "records_sha256": _canonical_sha256(rows),
        }
        _write_json(output / f"summary_shard_{shard_index:02d}.json", summary)
        return summary

    def merge_cifar(self, dataset: str, shard_count: int) -> dict[str, Any]:
        self.verify_preregistration()
        directory = self.artifacts / "canonical" / dataset
        expected = len(self.config["cifar_conditions"]) * len(self.config[dataset]["seeds"])
        return self._merge_shards(directory, shard_count, expected=expected)

    def _merge_shards(self, directory: Path, shard_count: int, *, expected: int) -> dict[str, Any]:
        merged = directory / "lives.jsonl"
        if merged.exists():
            rows = _read_jsonl(merged)
            if len(rows) != expected:
                raise RuntimeError("existing merged output has an unexpected size")
            return _read_json(directory / "manifest.json")
        rows = []
        for index in range(shard_count):
            summary = _read_json(directory / "shards" / f"summary_shard_{index:02d}.json")
            part = _read_jsonl(directory / "shards" / f"lives_shard_{index:02d}.jsonl")
            if (
                summary["status"] != "SHARD_COMPLETED"
                or summary["records_sha256"] != _canonical_sha256(part)
            ):
                raise RuntimeError(f"invalid shard {index}")
            rows.extend(part)
        rows.sort(key=lambda row: str(row["record_key"]))
        if len(rows) != expected or len({str(row["record_key"]) for row in rows}) != expected:
            raise RuntimeError(f"expected {expected} unique records, got {len(rows)}")
        for row in rows:
            _append_jsonl(merged, row)
        manifest = {
            "schema_version": "5.0.0",
            "status": "EVALUATION_COMPLETED",
            "host": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(self.device),
            "shards": shard_count,
            "lives": len(rows),
            "records_sha256": _canonical_sha256(rows),
            "official_test_used": False,
        }
        _write_json(directory / "manifest.json", manifest)
        return manifest

    def _evolved_genome(self) -> GenomeV2:
        return GenomeV2.from_dict(
            _read_json(self.discovery / "evolved_genome.json")
        )

    def _cifar_data(self, dataset: str) -> CIFARTrainOnly:
        root = (self.project / str(self.config["provenance"]["data_root"])).resolve()
        return CIFARTrainOnly(
            root,
            dataset,
            split_seed=int(self.config["data_policy"]["cifar_split_seed"]),
        )

    def _tracked_files(self) -> list[Path]:
        paths = [self.config_path]
        paths.extend(sorted((self.project / "docs").glob("*.md")))
        paths.extend(sorted((self.project / "src" / "neurodev_phase5").rglob("*.py")))
        paths.extend(sorted((self.project / "tests").rglob("*.py")))
        return sorted(set(paths))

    def _input_hashes(self) -> dict[str, str]:
        provenance = self.config["provenance"]
        final487 = (self.project / str(provenance["phase487_final"])).resolve()
        data_root = (self.project / str(provenance["data_root"])).resolve()
        paths = [
            final487,
            data_root / "cifar10" / "cifar-10-binary.tar.gz",
            data_root / "cifar100" / "cifar-100-binary.tar.gz",
        ]
        return {str(path): _sha256_file(path) for path in paths}


def _dataclass_from_mapping[T](kind: type[T], payload: dict[str, Any]) -> T:
    allowed = {field.name for field in fields(cast(Any, kind))}
    return kind(**{key: value for key, value in payload.items() if key in allowed})


def _random_control_genome(seed: int) -> GenomeV2:
    rng = random.Random(seed)
    return GenomeV2(
        "p5-random-control",
        "p5-control",
        0,
        (0.0,) * 64 + tuple(rng.uniform(-1.0, 1.0) for _ in range(16)),
        birth_operation="P5_RANDOM_GENE_CONTROL",
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_json(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"expected JSON object: {path}")
    return cast(dict[str, Any], loaded)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not all(isinstance(row, dict) for row in rows):
        raise TypeError(f"expected JSON objects: {path}")
    return cast(list[dict[str, Any]], rows)


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _tree_sha256(paths: list[Path]) -> str:
    return _canonical_sha256([(str(path), _sha256_file(path)) for path in paths])

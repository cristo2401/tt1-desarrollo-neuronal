"""Orquestación reanudable de la campaña canónica Phase 4.5."""

from __future__ import annotations

import copy
import gc
import json
import platform
import socket
import time
from pathlib import Path
from typing import Any, cast

import torch
from neurodev_phase4.evaluation.neural_data import FashionEvolutionData
from omegaconf import OmegaConf

from neurodev_phase45.data import MultidomainTasks
from neurodev_phase45.evaluation import make_scenario, nearest_static_width, run_lifetime
from neurodev_phase45.genomes import SourceGenomes, load_source_genomes
from neurodev_phase45.io import append_jsonl, canonical_sha256, read_jsonl, write_json
from neurodev_phase45.provenance import build_provenance
from neurodev_phase45.pruning_probe import run_dormant_probe


class CausalCampaign:
    def __init__(
        self,
        project: Path,
        config: dict[str, Any],
        output: Path,
        device: torch.device,
        *,
        pilot: bool,
    ) -> None:
        self.project = project
        self.config = config
        self.output = output
        self.device = device
        self.pilot = pilot
        self.records_path = output / "lives.jsonl"
        self.pruning_path = output / "pruning_probe.json"
        self.completed = {str(row["record_key"]): row for row in read_jsonl(self.records_path)}
        self.phase4_root = (project / str(config["provenance"]["phase4_root"])).resolve()
        self.campaigns = (project / str(config["provenance"]["phase4_campaigns"])).resolve()
        self.phase4_config = self._load_phase4_config()
        self.fashion = self._load_fashion()

    def run(self) -> dict[str, Any]:
        self._initialize()
        source_seeds = [int(item) for item in self.config["source_seeds"]]
        if self.pilot:
            source_seeds = source_seeds[:1]
        sources = {seed: load_source_genomes(self.campaigns, seed) for seed in source_seeds}
        fashion_seeds = [int(item) for item in self.config["fashion"]["evaluation_seeds"]]
        transfer_seeds = [int(item) for item in self.config["transfer"]["evaluation_seeds"]]
        if self.pilot:
            fashion_seeds = [int(self.config["pilot_seed"])]
            transfer_seeds = [int(self.config["pilot_seed"])]
        self._run_fashion(sources, fashion_seeds)
        self._run_transfer(sources, transfer_seeds)
        self._run_pruning(sources)
        rows = read_jsonl(self.records_path)
        summary = {
            "status": "COMPLETED",
            "pilot": self.pilot,
            "lives": len(rows),
            "fashion_lives": sum(row["experiment"] == "FASHION_FACTORIAL" for row in rows),
            "transfer_lives": sum(row["experiment"] == "GENOTYPE_TRANSFER" for row in rows),
            "all_feasible": all(bool(row["metrics"]["feasible"]) for row in rows),
            "official_test_used": False,
            "validation_used_for_transfer": False,
            "records_sha256": canonical_sha256(rows),
        }
        write_json(self.output / "summary.json", summary)
        manifest = json.loads((self.output / "manifest.json").read_text(encoding="utf-8"))
        manifest["status"] = "COMPLETED"
        manifest["completed_at_unix"] = time.time()
        write_json(self.output / "manifest.json", manifest)
        return summary

    def _initialize(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        provenance = build_provenance(self.project, self.config)
        provenance_path = self.output / "provenance.json"
        if provenance_path.exists():
            existing = json.loads(provenance_path.read_text(encoding="utf-8"))
            if existing != provenance:
                raise RuntimeError("provenance changed while resuming Phase 4.5")
        else:
            write_json(provenance_path, provenance)
        manifest_path = self.output / "manifest.json"
        if not manifest_path.exists():
            write_json(
                manifest_path,
                {
                    "schema_version": "4.5.0",
                    "status": "RUNNING",
                    "pilot": self.pilot,
                    "device": str(self.device),
                    "host": socket.gethostname(),
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "started_at_unix": time.time(),
                },
            )

    def _run_fashion(self, sources: dict[int, SourceGenomes], evaluation_seeds: list[int]) -> None:
        conditions = [str(item) for item in self.config["fashion"]["conditions"]]
        for source_seed, source in sources.items():
            for evaluation_seed in evaluation_seeds:
                full = self._life(
                    experiment="FASHION_FACTORIAL",
                    source=source,
                    source_seed=source_seed,
                    evaluation_seed=evaluation_seed,
                    condition="FULL_G20",
                    family="fashion_mnist",
                    data=self.fashion,
                    input_features=784,
                    classes=10,
                    initial_width=128,
                    allow_growth=True,
                )
                target = int(full["detail"]["parameters_final"])
                for condition in conditions:
                    if condition == "FULL_G20":
                        continue
                    static = condition == "FULL_G20_STATIC_MATCHED"
                    width = nearest_static_width(784, 10, target) if static else 128
                    row = self._life(
                        experiment="FASHION_FACTORIAL",
                        source=source,
                        source_seed=source_seed,
                        evaluation_seed=evaluation_seed,
                        condition=condition,
                        family="fashion_mnist",
                        data=self.fashion,
                        input_features=784,
                        classes=10,
                        initial_width=width,
                        allow_growth=(
                            condition not in {"FULL_G20_NO_GROWTH", "FULL_G20_STATIC_MATCHED"}
                        ),
                    )
                    if static:
                        row["matched_target_parameters"] = target
                        row["matched_parameter_error"] = (
                            int(row["detail"]["parameters_final"]) - target
                        )
                        self._replace_record(row)

    def _run_transfer(self, sources: dict[int, SourceGenomes], evaluation_seeds: list[int]) -> None:
        conditions = [str(item) for item in self.config["transfer"]["conditions"]]
        families = [str(item) for item in self.config["transfer"]["families"]]
        if self.pilot:
            families = families[:2]
            conditions = conditions[:3]
        multidomain_root = (
            self.project / str(self.config["provenance"]["multidomain_root"])
        ).resolve()
        transfer_config = copy.deepcopy(self.phase4_config)
        transfer_config["training"]["steps_per_task"] = int(
            self.config["transfer"]["steps_per_task"]
        )
        transfer_config["training"]["batch_size"] = int(self.config["transfer"]["batch_size"])
        transfer_config["training"]["diagnostic_interval"] = int(
            self.config["transfer"]["diagnostic_interval"]
        )
        transfer_config["training"]["probe_size"] = int(self.config["transfer"]["probe_size"])
        original_config = self.phase4_config
        self.phase4_config = transfer_config
        try:
            for family in families:
                data = MultidomainTasks(
                    multidomain_root / family / "manifest.json",
                    int(self.config["transfer"]["task_groups"][family]),
                )
                for source_seed, source in sources.items():
                    for evaluation_seed in evaluation_seeds:
                        for condition in conditions:
                            self._life(
                                experiment="GENOTYPE_TRANSFER",
                                source=source,
                                source_seed=source_seed,
                                evaluation_seed=evaluation_seed,
                                condition=condition,
                                family=family,
                                data=data,
                                input_features=data.input_features,
                                classes=data.classes,
                                initial_width=128,
                                allow_growth=condition != "FULL_G20_NO_GROWTH",
                            )
                del data
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        finally:
            self.phase4_config = original_config

    def _run_pruning(self, sources: dict[int, SourceGenomes]) -> None:
        if self.pruning_path.exists():
            return
        rows: list[dict[str, Any]] = []
        widths = [int(item) for item in self.config["pruning_probe"]["widths"]]
        for source_seed, source in sources.items():
            for condition in ("FULL_G20", "NEUTRAL", "DEV_G20_LEARN_NEUTRAL"):
                genome = source.for_condition(condition)
                for width in widths:
                    row = run_dormant_probe(
                        genome=genome,
                        data=self.fashion,
                        width=width,
                        birth_age=int(self.config["pruning_probe"]["birth_age"]),
                        tolerance=float(
                            self.config["pruning_probe"]["expected_function_tolerance"]
                        ),
                        device=self.device,
                        seed=source_seed,
                    )
                    rows.append({"condition": condition, **row})
        write_json(
            self.pruning_path,
            {"status": "COMPLETED", "rows": rows, "sha256": canonical_sha256(rows)},
        )

    def _life(
        self,
        *,
        experiment: str,
        source: SourceGenomes,
        source_seed: int,
        evaluation_seed: int,
        condition: str,
        family: str,
        data: Any,
        input_features: int,
        classes: int,
        initial_width: int,
        allow_growth: bool,
    ) -> dict[str, Any]:
        record_key = ":".join(
            (experiment, family, str(source_seed), str(evaluation_seed), condition)
        )
        if record_key in self.completed:
            return self.completed[record_key]
        genome = source.for_condition(condition)
        scenario = make_scenario(evaluation_seed, family)
        print(
            f"[P4.5] {experiment} family={family} source={source_seed} "
            f"seed={evaluation_seed} condition={condition}",
            flush=True,
        )
        payload = run_lifetime(
            genome=genome,
            data=data,
            base_config=self.phase4_config,
            device=self.device,
            scenario=scenario,
            family=family,
            input_features=input_features,
            classes=classes,
            initial_width=initial_width,
            allow_growth=allow_growth,
        )
        row = {
            "record_key": record_key,
            "experiment": experiment,
            "source_seed": source_seed,
            "evaluation_seed": evaluation_seed,
            "condition": condition,
            **payload,
        }
        append_jsonl(self.records_path, row)
        self.completed[record_key] = row
        gc.collect()
        return row

    def _replace_record(self, row: dict[str, Any]) -> None:
        self.completed[str(row["record_key"])] = row
        ordered = list(self.completed.values())
        temporary = self.records_path.with_suffix(".jsonl.tmp")
        temporary.write_text(
            "".join(
                json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in ordered
            ),
            encoding="utf-8",
        )
        temporary.replace(self.records_path)

    def _load_phase4_config(self) -> dict[str, Any]:
        path = (self.project / str(self.config["provenance"]["phase4_config"])).resolve()
        return cast(dict[str, Any], OmegaConf.to_container(OmegaConf.load(path), resolve=True))

    def _load_fashion(self) -> FashionEvolutionData:
        data_config = self.phase4_config["data"]
        config_path = (self.project / str(self.config["provenance"]["phase4_config"])).resolve()
        phase4 = config_path.parents[2]
        return FashionEvolutionData(
            (phase4 / str(data_config["data_dir"])).resolve(),
            (phase4 / str(data_config["split_manifest"])).resolve(),
            tuple(_pair(item) for item in data_config["evo_pairs"]),
            tuple(_pair(item) for item in data_config["meta_pairs"]),
        )


def _pair(values: object) -> tuple[int, int]:
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("class pair must have two values")
    return int(values[0]), int(values[1])

"""Campaña neuronal auditable de evolución, controles y metaevaluación."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from neurodev_phase4.evaluation.fitness import GenomeEvaluation
from neurodev_phase4.evaluation.genome_evaluator import GenomeEvaluator
from neurodev_phase4.evaluation.neural_data import FashionEvolutionData
from neurodev_phase4.evaluation.neural_lifetime import NeuralLifetimeRunner
from neurodev_phase4.evaluation.scenario_bundle import ScenarioBundle, ScenarioSchedule
from neurodev_phase4.evaluation.serialization import evaluation_to_dict
from neurodev_phase4.evaluation.task_families import FROZEN_TASK_FAMILIES, TaskFamily
from neurodev_phase4.evolution.archive import QDArchive
from neurodev_phase4.evolution.checkpoint import save_population_checkpoint
from neurodev_phase4.evolution.diversity import (
    effective_lineage_count,
    genotype_diversity,
    phenotype_diversity,
)
from neurodev_phase4.evolution.engine import EvolutionConfig, EvolutionEngine
from neurodev_phase4.evolution.evolvability import (
    MutantOutcome,
    evolvability_metrics,
)
from neurodev_phase4.genome.operators import gaussian_mutation
from neurodev_phase4.genome.representation import (
    BLOCK_SLICES,
    FROZEN_GENOME_SPEC,
    GenomeBlock,
    TypedGenome,
)

CONDITIONS: dict[str, tuple[tuple[str, ...], bool]] = {
    "EVOLVED_JOINT": (("g_dev", "g_learn"), True),
    "EVOLVED_DEV": (("g_dev",), True),
    "EVOLVED_LEARN": (("g_learn",), True),
    "ISLANDS_NO_MIGRATION": (("g_dev", "g_learn"), False),
}


class NeuralEvolutionCampaign:
    def __init__(
        self,
        config: dict[str, Any],
        data: FashionEvolutionData,
        device: torch.device,
        output_dir: Path,
        *,
        condition: str,
        seed: int,
        generations: int,
    ) -> None:
        if condition not in {*CONDITIONS, "RANDOM_GENOME_SEARCH"}:
            raise ValueError(f"unknown Phase 4 condition: {condition}")
        if generations < 0:
            raise ValueError("generations cannot be negative")
        self.config = config
        self.data = data
        self.device = device
        self.output_dir = output_dir
        self.condition = condition
        self.seed = seed
        self.generations = generations
        self.evo_family = _family("FMNIST_EVO_5X2")
        self.meta_family = _family("FMNIST_META_HELDOUT")
        self.meta_schedule = ScenarioSchedule(seed + 900_003)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> dict[str, Any]:
        manifest = self._manifest("RUNNING")
        _write_json(self.output_dir / "manifest.json", manifest)
        if self.condition == "RANDOM_GENOME_SEARCH":
            records = self._run_random_search()
        else:
            records = self._run_evolution()
        summary = self._summarize(records)
        _write_json(self.output_dir / "summary.json", summary)
        _write_json(self.output_dir / "manifest.json", self._manifest("COMPLETED"))
        return summary

    def _run_evolution(self) -> list[dict[str, Any]]:
        active_blocks, migration = CONDITIONS[self.condition]
        evolution = self.config["evolution"]
        engine = EvolutionEngine(
            self.seed,
            EvolutionConfig(
                mutation_sigma=float(evolution["mutation_sigma"]),
                migration_interval=int(evolution["migration_interval"]),
                active_blocks=active_blocks,
                migration_enabled=migration,
            ),
        )
        records: list[dict[str, Any]] = []
        for generation in range(self.generations + 1):
            bundle = engine.scenarios.create(generation, self.evo_family, 1)
            evaluations, details = self._evaluate(engine.population.genomes, bundle)
            for evaluation in evaluations:
                engine.mark_evaluation_started(evaluation.genome_id)
                engine.mark_evaluation_completed(evaluation)
            record = self._generation_record(
                generation,
                engine.population.genomes,
                evaluations,
                bundle,
                details,
                qd_cells=len(engine.archive.cells),
            )
            champion = max(evaluations, key=lambda item: item.fitness.scalar_control)
            record["neutral_control"] = self._neutral_control(generation, bundle)
            self._optional_meta(record, champion, generation)
            self._optional_evolvability(record, champion, generation)
            _write_json(self.output_dir / f"generation_{generation:03d}.json", record)
            records.append(record)
            if generation < self.generations:
                engine.commit_generation(evaluations)
                save_population_checkpoint(
                    self.output_dir / f"checkpoint_g{generation + 1:03d}.pt", engine
                )
        _write_json(self.output_dir / "engine_state.json", engine.state_summary())
        _write_json(self.output_dir / "genealogy.json", engine.genealogy.state_dict())
        _write_json(
            self.output_dir / "migration_records.json",
            [asdict(record) for record in engine.migration_records],
        )
        return records

    def _run_random_search(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        schedule = ScenarioSchedule(self.seed + 3)
        archive = QDArchive(3)
        for generation in range(self.generations + 1):
            genomes = _random_genomes(self.seed, generation)
            bundle = schedule.create(generation, self.evo_family, 1)
            evaluations, details = self._evaluate(genomes, bundle)
            for evaluation in evaluations:
                archive.update(evaluation)
            record = self._generation_record(
                generation,
                genomes,
                evaluations,
                bundle,
                details,
                qd_cells=len(archive.cells),
            )
            champion = max(evaluations, key=lambda item: item.fitness.scalar_control)
            record["neutral_control"] = self._neutral_control(generation, bundle)
            self._optional_meta(record, champion, generation)
            self._optional_evolvability(record, champion, generation)
            _write_json(self.output_dir / f"generation_{generation:03d}.json", record)
            _write_json(
                self.output_dir / f"population_g{generation:03d}.json",
                {"genomes": [genome.to_dict() for genome in genomes]},
            )
            records.append(record)
        return records

    def _evaluate(
        self, genomes: tuple[TypedGenome, ...], bundle: ScenarioBundle
    ) -> tuple[tuple[GenomeEvaluation, ...], dict[str, dict[str, Any]]]:
        runner = NeuralLifetimeRunner(self.data, self.config, self.device)
        evaluator = GenomeEvaluator()
        evaluations = tuple(
            evaluator.evaluate(genome, bundle, runner) for genome in genomes
        )
        return evaluations, runner.details

    def _neutral_control(
        self, generation: int, bundle: ScenarioBundle
    ) -> dict[str, Any]:
        neutral = TypedGenome(
            f"neutral-control-g{generation:03d}",
            "neutral-control",
            generation,
            (0.0,) * FROZEN_GENOME_SPEC.dimensions,
        )
        evaluations, details = self._evaluate((neutral,), bundle)
        return {
            "evaluation": evaluation_to_dict(evaluations[0]),
            "details": details,
        }

    def _optional_meta(
        self,
        record: dict[str, Any],
        champion: GenomeEvaluation,
        generation: int,
    ) -> None:
        probes = {int(value) for value in self.config["evolution"]["meta_probe_generations"]}
        if generation not in probes:
            return
        genome = _find_genome(record["population"], champion.genome_id)
        bundle = self.meta_schedule.create(generation, self.meta_family, 1)
        evaluations, details = self._evaluate((genome,), bundle)
        if evaluations[0].partition.value != "T_META":
            raise RuntimeError("meta probe crossed the partition boundary")
        record["meta_probe"] = {
            "selection_feedback": False,
            "bundle_hash": bundle.bundle_hash,
            "evaluation": evaluation_to_dict(evaluations[0]),
            "details": details,
        }

    def _optional_evolvability(
        self,
        record: dict[str, Any],
        champion: GenomeEvaluation,
        generation: int,
    ) -> None:
        if generation not in {0, 20}:
            return
        genome = _find_genome(record["population"], champion.genome_id)
        count = int(self.config["evolution"]["evolvability_cloud"])
        rng = random.Random(self.seed + 70_001 + generation)
        mutants = tuple(
            gaussian_mutation(
                genome,
                child_id=f"evolvability-g{generation:03d}-{index:02d}",
                generation=genome.generation + 1,
                rng=rng,
                sigma=float(self.config["evolution"]["mutation_sigma"]),
            )[0]
            for index in range(count)
        )
        bundle = self.meta_schedule.create(generation + 10_000, self.meta_family, 1)
        evaluations, details = self._evaluate(mutants, bundle)
        parent_meta = record.get("meta_probe")
        parent_quality = (
            _scalar_control(parent_meta["evaluation"]["fitness"])
            if parent_meta is not None
            else champion.fitness.scalar_control
        )
        outcomes = tuple(
            MutantOutcome(item.fitness.scalar_control, item.phenotype_mean)
            for item in evaluations
        )
        report = evolvability_metrics(
            genome.genome_id,
            parent_quality,
            outcomes,
            minimum_quality=parent_quality - 0.05,
        )
        record["evolvability"] = {
            "report": asdict(report),
            "evaluations": [evaluation_to_dict(item) for item in evaluations],
            "details": details,
        }

    def _generation_record(
        self,
        generation: int,
        genomes: tuple[TypedGenome, ...],
        evaluations: tuple[GenomeEvaluation, ...],
        bundle: ScenarioBundle,
        details: dict[str, dict[str, Any]],
        qd_cells: int | None,
    ) -> dict[str, Any]:
        champion = max(evaluations, key=lambda item: item.fitness.scalar_control)
        scalars = sorted(item.fitness.scalar_control for item in evaluations)
        return {
            "generation": generation,
            "condition": self.condition,
            "seed": self.seed,
            "scenario_bundle_hash": bundle.bundle_hash,
            "population": [genome.to_dict() for genome in genomes],
            "evaluations": [evaluation_to_dict(item) for item in evaluations],
            "lifetime_details": details,
            "champion_genome_id": champion.genome_id,
            "champion_genome_hash": _find_genome(
                [genome.to_dict() for genome in genomes], champion.genome_id
            ).genome_hash,
            "best_scalar": scalars[-1],
            "median_scalar": (scalars[7] + scalars[8]) / 2,
            "viable_fraction": sum(item.fitness.feasible for item in evaluations)
            / len(evaluations),
            "genotype_diversity": genotype_diversity(genomes),
            "phenotype_diversity": phenotype_diversity(
                tuple(item.phenotype_mean for item in evaluations)
            ),
            "effective_lineages": effective_lineage_count(genomes),
            "qd_cells": qd_cells,
        }

    def _summarize(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        initial = records[0]
        final = records[-1]
        initial_eval = _evaluation_payload(initial)
        final_eval = _evaluation_payload(final)
        technical_pass = (
            float(final["viable_fraction"]) >= 0.80
            and float(final["effective_lineages"]) >= 2.0
            and int(final["qd_cells"] or 0) >= 3
            and float(final["genotype_diversity"])
            >= 0.10 * float(initial["genotype_diversity"])
            and all(
                item["fitness"]["feasible"]
                for record in records
                for item in record["evaluations"]
            )
        )
        return {
            "schema_version": self.config["schema_version"],
            "condition": self.condition,
            "seed": self.seed,
            "generations": self.generations,
            "evaluated_lives": sum(_record_lives(record) for record in records),
            "official_test_loaded": self.data.evidence["official_test_loaded"],
            "initial_champion": initial_eval,
            "final_champion": final_eval,
            "delta_best_scalar": float(final["best_scalar"]) - float(initial["best_scalar"]),
            "delta_median_scalar": float(final["median_scalar"])
            - float(initial["median_scalar"]),
            "diversity_retained_fraction": float(final["genotype_diversity"])
            / max(float(initial["genotype_diversity"]), 1e-12),
            "technical_gate": technical_pass,
            "data_evidence": self.data.evidence,
        }

    def _manifest(self, status: str) -> dict[str, Any]:
        return {
            "status": status,
            "condition": self.condition,
            "seed": self.seed,
            "generations": self.generations,
            "config_hash": _sha256_json(self.config),
            "protocol": "docs/NEURAL_EVOLUTION_PROTOCOL.md",
            "protocol_sha256": _sha256_file(
                Path(__file__).parents[3] / "docs" / "NEURAL_EVOLUTION_PROTOCOL.md"
            ),
            "test_partition_opened": bool(self.data.evidence["official_test_loaded"]),
        }


def _random_genomes(seed: int, generation: int) -> tuple[TypedGenome, ...]:
    rng = random.Random(seed + 1_000_003 * (generation + 1))
    sigma = 0.10 * (generation + 1) ** 0.5
    active = (GenomeBlock.DEVELOPMENT, GenomeBlock.LEARN)
    genomes: list[TypedGenome] = []
    for index in range(16):
        values = [0.0] * FROZEN_GENOME_SPEC.dimensions
        for block in active:
            region = BLOCK_SLICES[block]
            for gene_index in range(region.start, region.stop):
                values[gene_index] = min(3.0, max(-3.0, rng.gauss(0.0, sigma)))
        genomes.append(
            TypedGenome(
                f"random-g{generation:03d}-{index:02d}",
                f"random-lineage-{index // 4}",
                generation,
                tuple(values),
                birth_operation="INDEPENDENT_RANDOM_SEARCH",
            )
        )
    return tuple(genomes)


def _family(family_id: str) -> TaskFamily:
    return next(family for family in FROZEN_TASK_FAMILIES if family.family_id == family_id)


def _find_genome(payload: list[dict[str, Any]], genome_id: str) -> TypedGenome:
    for item in payload:
        if item["genome_id"] == genome_id:
            return TypedGenome.from_dict(item)
    raise KeyError(genome_id)


def _evaluation_payload(record: dict[str, Any]) -> dict[str, Any]:
    genome_id = record["champion_genome_id"]
    return next(item for item in record["evaluations"] if item["genome_id"] == genome_id)


def _record_lives(record: dict[str, Any]) -> int:
    count = len(record["evaluations"]) + 1
    count += int("meta_probe" in record)
    if "evolvability" in record:
        count += len(record["evolvability"]["evaluations"])
    return count


def _scalar_control(fitness: dict[str, Any]) -> float:
    return (
        0.30 * float(fitness["performance"])
        + 0.25 * float(fitness["adaptation"])
        + 0.20 * float(fitness["retention"])
        + 0.15 * float(fitness["negative_cost"])
        + 0.10 * float(fitness["negative_instability"])
    )


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    temporary.replace(path)


def _sha256_json(payload: object) -> str:
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

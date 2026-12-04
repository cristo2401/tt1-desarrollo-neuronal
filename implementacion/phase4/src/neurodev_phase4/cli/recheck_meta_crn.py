"""Reevalúa snapshots meta preseleccionados con CRN fijo, sin feedback evolutivo."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, cast

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from omegaconf import OmegaConf

from neurodev_phase4.evaluation.genome_evaluator import GenomeEvaluator
from neurodev_phase4.evaluation.neural_data import FashionEvolutionData
from neurodev_phase4.evaluation.neural_lifetime import NeuralLifetimeRunner
from neurodev_phase4.evaluation.scenario_bundle import ScenarioSchedule
from neurodev_phase4.evaluation.serialization import evaluation_to_dict
from neurodev_phase4.evaluation.task_families import FROZEN_TASK_FAMILIES
from neurodev_phase4.genome.representation import TypedGenome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("the fixed-CRN meta recheck already exists")
    config = cast(
        dict[str, Any], OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    )
    phase4_dir = args.config.resolve().parents[2]
    data_config = config["data"]
    data = FashionEvolutionData(
        (phase4_dir / data_config["data_dir"]).resolve(),
        (phase4_dir / data_config["split_manifest"]).resolve(),
        tuple(_pair(pair) for pair in data_config["evo_pairs"]),
        tuple(_pair(pair) for pair in data_config["meta_pairs"]),
    )
    torch.set_num_threads(int(config["runtime"]["cpu_threads"]))
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    meta_family = next(
        item for item in FROZEN_TASK_FAMILIES if item.family_id == "FMNIST_META_HELDOUT"
    )
    results: list[dict[str, Any]] = []
    for run_dir in sorted(args.campaign_root.iterdir()):
        manifest = run_dir / "manifest.json"
        if not manifest.exists() or _read_json(manifest)["status"] != "COMPLETED":
            continue
        generation0 = _read_json(run_dir / "generation_000.json")
        seed = int(generation0["seed"])
        condition = str(generation0["condition"])
        bundle = ScenarioSchedule(seed + 2_100_003).create(0, meta_family, 1)
        for generation in (0, 5, 10, 20):
            payload = _read_json(run_dir / f"generation_{generation:03d}.json")
            genome = _champion_genome(payload)
            runner = NeuralLifetimeRunner(data, config, device)
            evaluation = GenomeEvaluator().evaluate(genome, bundle, runner)
            results.append(
                {
                    "run_id": run_dir.name,
                    "condition": condition,
                    "seed": seed,
                    "generation": generation,
                    "selection_feedback": False,
                    "bundle_hash": bundle.bundle_hash,
                    "genome_hash": genome.genome_hash,
                    "evaluation": evaluation_to_dict(evaluation),
                    "details": runner.details,
                }
            )
    payload = {
        "status": "COMPLETED_BEFORE_GLOBAL_FREEZE",
        "reason": "FIX_META_SNAPSHOT_CRN_WITH_PRESELECTED_CHAMPIONS",
        "selection_feedback": False,
        "official_test_loaded": data.evidence["official_test_loaded"],
        "results": results,
    }
    payload["sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    _write_json(args.output, payload)
    print(json.dumps({"evaluations": len(results), "test_loaded": False}, indent=2))


def _champion_genome(generation: dict[str, Any]) -> TypedGenome:
    champion_id = generation["champion_genome_id"]
    return TypedGenome.from_dict(
        next(item for item in generation["population"] if item["genome_id"] == champion_id)
    )


def _pair(values: object) -> tuple[int, int]:
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("class pairs must contain exactly two labels")
    return int(values[0]), int(values[1])


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"{path}: expected JSON object")
    return payload


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    )
    temporary.replace(path)


if __name__ == "__main__":
    main()

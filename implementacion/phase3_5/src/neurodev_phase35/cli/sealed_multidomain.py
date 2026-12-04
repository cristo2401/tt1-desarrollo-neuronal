"""Abre una vez el test de un escenario multidominio después del freeze global."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any, cast

import torch
from neurodev.observability.hashing import canonical_sha256
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from torch import Tensor

from neurodev_phase35.analysis.multidomain import SCENARIOS
from neurodev_phase35.data.multidomain import MultidomainManifest
from neurodev_phase35.data.multidomain_sealed import load_sealed_scenario_test
from neurodev_phase35.experiments.checkpoint import load_payload, restore_model
from neurodev_phase35.experiments.rl_runner import evaluate_policy_on_seeds
from neurodev_phase35.experiments.runner import CONDITIONS
from neurodev_phase35.experiments.supervised_runner import _classification_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-marker", type=Path, required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--unlock", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.unlock != "I_UNDERSTAND_EACH_MULTIDOMAIN_TEST_IS_SINGLE_USE":
        raise PermissionError("sealed multidomain unlock phrase is incorrect")
    marker_path = args.freeze_marker.resolve()
    marker = cast(dict[str, Any], json.loads(marker_path.read_text(encoding="utf-8")))
    if marker["status"] not in {
        "MULTIDOMAIN_PROTOCOL_FROZEN",
        "MULTIDOMAIN_TESTS_PARTIALLY_OPENED",
    }:
        raise PermissionError("multidomain protocol is not in an openable state")
    scenario = args.scenario
    counts = cast(dict[str, Any], marker["test_open_count"])
    if int(counts[scenario]) != 0:
        raise PermissionError(f"sealed test {scenario} was already opened")
    project_dir = Path(str(marker["registry"])).parents[2]
    registry = cast(
        dict[str, Any], json.loads(Path(str(marker["registry"])).read_text(encoding="utf-8"))
    )
    run_dirs = _scenario_run_dirs(registry, scenario)
    if not args.execute:
        print(json.dumps({"status": "READY_BUT_STILL_SEALED", "scenario": scenario, "runs": 25}))
        return
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / f"TEST_OPENED_{scenario.upper()}.json"
    _write_json(
        lock_path,
        {
            "status": "TEST_OPENED_EVALUATION_IN_PROGRESS",
            "scenario": scenario,
            "freeze_marker": str(marker_path),
            "freeze_sha256": hashlib.sha256(marker_path.read_bytes()).hexdigest(),
        },
    )
    counts[scenario] = 1
    marker["status"] = "MULTIDOMAIN_TESTS_PARTIALLY_OPENED"
    _write_json(marker_path, marker)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for sealed multidomain evaluation")
    first_payload = load_payload(run_dirs[0] / "final.pt")
    config = cast(dict[str, Any], first_payload["config"])
    metric_keys: tuple[str, ...]
    if scenario in {"cartpole", "acrobot"}:
        rows, test_hash = _evaluate_rl(run_dirs, config, device)
        metric_keys = ("sealed_test_metric", "sealed_test_return", "sealed_test_success_rate")
    else:
        manifest_path = _resolve(project_dir, str(config["data"]["manifest"]))
        features, labels, test_hash = load_sealed_scenario_test(project_dir, manifest_path)
        classes = MultidomainManifest.load(manifest_path).classes
        rows = _evaluate_supervised(run_dirs, features, labels, classes, device)
        metric_keys = (
            "sealed_test_metric",
            "sealed_test_accuracy",
            "sealed_test_balanced_accuracy",
            "sealed_test_macro_f1",
        )
    by_seed = {
        seed: {row["condition"]: row for row in rows if int(row["seed"]) == seed}
        for seed in marker["seeds"]
    }
    aggregate = {
        "schema_version": "3.5.1",
        "status": "SEALED_MULTIDOMAIN_TEST_EVALUATED_ONCE",
        "scenario": scenario,
        "test_identity_sha256": test_hash,
        "seeds": marker["seeds"],
        "conditions": {
            condition: {
                key: _mean_ci(
                    [float(row[key]) for row in rows if row["condition"] == condition]
                )
                for key in metric_keys
            }
            for condition in CONDITIONS
        },
        "paired_adaptive_minus_control": {
            control: {
                key: _mean_ci(
                    [
                        float(by_seed[seed]["ADAPTIVE"][key])
                        - float(by_seed[seed][control][key])
                        for seed in marker["seeds"]
                    ]
                )
                for key in metric_keys
            }
            for control in CONDITIONS
            if control != "ADAPTIVE"
        },
        "rows": rows,
    }
    output = output_dir / f"sealed_{scenario}.json"
    _write_json(output, aggregate)
    marker = cast(dict[str, Any], json.loads(marker_path.read_text(encoding="utf-8")))
    counts = cast(dict[str, Any], marker["test_open_count"])
    if all(int(counts[item]) == 1 for item in SCENARIOS):
        marker["status"] = "MULTIDOMAIN_ALL_TESTS_OPENED_ONCE"
    _write_json(marker_path, marker)
    _write_json(
        lock_path,
        {
            "status": "TEST_OPENED_EVALUATION_COMPLETED",
            "scenario": scenario,
            "result": str(output),
            "test_identity_sha256": test_hash,
        },
    )
    print(f"sealed multidomain evaluation completed once: {output}")


def _scenario_run_dirs(registry: dict[str, Any], scenario: str) -> list[Path]:
    entries = cast(dict[str, Any], registry["runs"])
    paths: list[Path] = []
    for seed in registry["canonical_seeds"]:
        for condition in CONDITIONS:
            entry = cast(dict[str, Any], entries[f"{scenario}:{seed}:{condition}"])
            path = Path(str(entry["run_dir"]))
            if not (path / "final.pt").is_file():
                raise FileNotFoundError(f"frozen checkpoint missing: {path}")
            paths.append(path)
    return paths


def _evaluate_supervised(
    run_dirs: list[Path],
    features: Tensor,
    labels: Tensor,
    classes: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        model, _ = restore_model(run_dir / "final.pt", device)
        model.eval()
        predictions: list[Tensor] = []
        with torch.inference_mode():
            for offset in range(0, len(labels), 1024):
                batch = features[offset : offset + 1024].to(device)
                predictions.append(model(batch).argmax(dim=1).cpu())
        accuracy, balanced, macro_f1 = _classification_metrics(
            torch.cat(predictions), labels, classes
        )
        row = {
            "run_id": summary["run_id"],
            "seed": summary["seed"],
            "condition": summary["condition"],
            "sealed_test_metric": balanced,
            "sealed_test_accuracy": accuracy,
            "sealed_test_balanced_accuracy": balanced,
            "sealed_test_macro_f1": macro_f1,
        }
        _write_json(run_dir / "sealed_multidomain_test.json", row)
        rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def _evaluate_rl(
    run_dirs: list[Path], config: dict[str, Any], device: torch.device
) -> tuple[list[dict[str, Any]], str]:
    values = config["evaluation"]
    base = int(values["sealed_test_seed_base"])
    seeds = tuple(base + index for index in range(int(values["sealed_test_episodes"])))
    test_hash = canonical_sha256(
        {"environment": config["environment"]["id"], "evaluation_seeds": seeds}
    )
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        restored, _ = restore_model(run_dir / "final.pt", device)
        model = cast(DynamicMLP, restored)
        result = evaluate_policy_on_seeds(
            model,
            str(config["environment"]["id"]),
            seeds,
            device,
            score_min_return=float(values["score_min_return"]),
            score_max_return=float(values["score_max_return"]),
            success_return=float(values["success_return"]),
        )
        row = {
            "run_id": summary["run_id"],
            "seed": summary["seed"],
            "condition": summary["condition"],
            "sealed_test_metric": result.score,
            "sealed_test_return": result.mean_return,
            "sealed_test_success_rate": result.success_rate,
        }
        _write_json(run_dir / "sealed_multidomain_test.json", row)
        rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows, test_hash


def _mean_ci(values: list[float]) -> dict[str, float | int]:
    mean = statistics.mean(values)
    deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    critical = 2.776 if len(values) == 5 else 1.96
    half_width = critical * deviation / math.sqrt(len(values))
    return {
        "n": len(values),
        "mean": mean,
        "standard_deviation": deviation,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def _resolve(project: Path, value: str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project / path).resolve()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

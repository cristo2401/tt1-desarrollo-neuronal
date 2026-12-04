"""Abre una sola vez el test CIFAR-10 después de congelar protocolo y validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from neurodev_phase35.data.cifar10 import CIFAR10SplitManifest, load_sealed_test
from neurodev_phase35.experiments.checkpoint import load_payload, restore_model
from neurodev_phase35.experiments.runner import CONDITIONS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-marker", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--unlock", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.unlock != "I_UNDERSTAND_TEST_IS_SINGLE_USE":
        raise PermissionError("sealed test unlock phrase is incorrect")
    marker_path = args.freeze_marker.resolve()
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker["status"] != "PROTOCOL_FROZEN_TEST_MAY_BE_OPENED_ONCE":
        raise PermissionError("protocol has not been frozen")
    if int(marker["test_open_count"]) != 0:
        raise PermissionError("sealed test was already opened")
    if not args.execute:
        print(
            json.dumps(
                {"status": "READY_BUT_STILL_SEALED", "runs": len(marker["run_ids"])},
                indent=2,
            )
        )
        return
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name("TEST_OPENED_LOCK.json")
    _write_json(
        lock,
        {
            "status": "TEST_OPENED_EVALUATION_IN_PROGRESS",
            "freeze_marker": str(marker_path),
            "freeze_sha256": hashlib.sha256(marker_path.read_bytes()).hexdigest(),
        },
    )
    marker["test_open_count"] = 1
    marker["status"] = "PROTOCOL_FROZEN_TEST_OPENED"
    _write_json(marker_path, marker)

    runs = _resolve_runs(args.runs_dir.resolve(), tuple(marker["run_ids"]))
    first_payload = load_payload(runs[0] / "final.pt")
    project_dir = runs[0].parent.parent
    config = first_payload["config"]
    data_root = _resolve(project_dir, str(config["data"]["data_root"]))
    manifest_path = _resolve(project_dir, str(config["data"]["split_manifest"]))
    split = CIFAR10SplitManifest.load(manifest_path)
    images, labels, test_hash = load_sealed_test(data_root)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable for sealed evaluation")
    rows: list[dict[str, Any]] = []
    for run_dir in runs:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        model, _ = restore_model(run_dir / "final.pt", device)
        loss, accuracy = _evaluate(
            model,
            images,
            labels,
            split.channel_mean,
            split.channel_std,
            device,
            int(config["data"]["evaluation_batch_size"]),
        )
        row = {
            "run_id": summary["run_id"],
            "seed": summary["seed"],
            "condition": summary["condition"],
            "sealed_test_loss": loss,
            "sealed_test_accuracy": accuracy,
            "test_file_sha256": test_hash,
        }
        _write_json(run_dir / "sealed_test.json", row)
        rows.append(row)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    by_seed = {
        seed: {row["condition"]: row for row in rows if int(row["seed"]) == seed}
        for seed in marker["seeds"]
    }
    aggregate = {
        "schema_version": "3.5.0",
        "status": "SEALED_TEST_EVALUATED_ONCE",
        "test_file_sha256": test_hash,
        "seeds": marker["seeds"],
        "conditions": {
            condition: _mean_ci(
                [
                    float(row["sealed_test_accuracy"])
                    for row in rows
                    if row["condition"] == condition
                ]
            )
            for condition in CONDITIONS
        },
        "paired_adaptive_minus_control": {
            control: _mean_ci(
                [
                    float(by_seed[seed]["ADAPTIVE"]["sealed_test_accuracy"])
                    - float(by_seed[seed][control]["sealed_test_accuracy"])
                    for seed in marker["seeds"]
                ]
            )
            for control in CONDITIONS
            if control != "ADAPTIVE"
        },
        "rows": rows,
    }
    _write_json(output, aggregate)
    _write_json(
        lock,
        {
            "status": "TEST_OPENED_EVALUATION_COMPLETED",
            "freeze_marker": str(marker_path),
            "result": str(output),
            "test_file_sha256": test_hash,
        },
    )
    print(f"sealed evaluation completed once: {output}")


def _resolve_runs(runs_dir: Path, run_ids: tuple[str, ...]) -> list[Path]:
    paths = [runs_dir / run_id for run_id in run_ids]
    missing = [str(path) for path in paths if not (path / "final.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"frozen run checkpoints missing: {missing}")
    return paths


def _evaluate(
    model: nn.Module,
    images: Tensor,
    labels: Tensor,
    mean_values: tuple[float, float, float],
    std_values: tuple[float, float, float],
    device: torch.device,
    batch_size: int,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    mean = torch.tensor(mean_values, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std_values, device=device).view(1, 3, 1, 1)
    with torch.inference_mode():
        for offset in range(0, len(labels), batch_size):
            observations = images[offset : offset + batch_size].to(device).float().div_(255.0)
            observations = (observations - mean) / std
            targets = labels[offset : offset + batch_size].to(device)
            logits = model(observations)
            total_loss += float(
                nn.functional.cross_entropy(logits, targets, reduction="sum").item()
            )
            total_correct += int((logits.argmax(dim=1) == targets).sum().item())
    return total_loss / len(labels), total_correct / len(labels)


def _mean_ci(values: list[float]) -> dict[str, float | int]:
    mean = statistics.mean(values)
    standard_deviation = statistics.stdev(values) if len(values) > 1 else 0.0
    critical = 2.776 if len(values) == 5 else 1.96
    half_width = critical * standard_deviation / math.sqrt(len(values))
    return {
        "n": len(values),
        "mean": mean,
        "standard_deviation": standard_deviation,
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

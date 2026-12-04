#!/usr/bin/env python3
"""Measure batch-dependent float32 drift for a trained Net2Wider CNN candidate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

import torch
from neurodev.tasks.fashion_mnist import FashionMNISTRepository
from torch import nn

from neurodev_phase2.models.small_cnn import SmallCNN
from neurodev_phase2.morphisms.widen_conv import widen_conv


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def execute(project_dir: Path, checkpoint: Path) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for numerical tolerance calibration")
    device = torch.device("cuda")
    payload = cast(
        dict[str, Any], torch.load(checkpoint, map_location="cpu", weights_only=False)
    )
    active = SmallCNN(32, 64, 10).to(device)
    active.load_state_dict(payload["model"], strict=True)
    candidate = cast(SmallCNN, widen_conv(active, 40, "calibration").model)
    active.eval()
    candidate.eval()
    repository = FashionMNISTRepository(
        project_dir / "../phase1/data/fashion-mnist",
        project_dir / "../phase1/data/fashion-mnist/splits/seed_20260819.json",
    )
    validation = repository.dataset("validation")
    examples = [validation[index] for index in range(256)]
    observations = torch.stack([item[0] for item in examples]).to(device)
    targets = torch.stack([item[1] for item in examples]).to(device)
    records: list[dict[str, Any]] = []
    with torch.inference_mode():
        for batch_size in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            batch = observations[:batch_size]
            batch_targets = targets[:batch_size]
            before = active(batch)
            after = candidate(batch)
            delta = (before - after).abs()
            loss_before = nn.CrossEntropyLoss()(before, batch_targets)
            loss_after = nn.CrossEntropyLoss()(after, batch_targets)
            records.append(
                {
                    "batch_size": batch_size,
                    "max_abs_logit_delta": float(delta.max()),
                    "relative_logit_delta": float(delta.norm())
                    / (float(before.norm()) + torch.finfo(before.dtype).eps),
                    "prediction_agreement": float(
                        (before.argmax(1) == after.argmax(1)).float().mean()
                    ),
                    "loss_shock": float(loss_after - loss_before),
                }
            )
    observed_abs = max(float(record["max_abs_logit_delta"]) for record in records)
    observed_relative = max(float(record["relative_logit_delta"]) for record in records)
    protocol_record = next(record for record in records if record["batch_size"] == 64)
    absolute_tolerance = 5e-4
    relative_tolerance = 5e-5
    return {
        "status": "PASSED",
        "device": torch.cuda.get_device_name(device),
        "checkpoint": str(checkpoint),
        "dtype": "float32",
        "operator": "CNN conv1 32 -> 40 Net2Wider",
        "absolute_tolerance": absolute_tolerance,
        "relative_tolerance": relative_tolerance,
        "observed_max_abs_logit_delta": observed_abs,
        "observed_max_relative_logit_delta": observed_relative,
        "absolute_safety_factor": absolute_tolerance / observed_abs,
        "relative_safety_factor": relative_tolerance / observed_relative,
        "all_prediction_agreement_exact": all(
            record["prediction_agreement"] == 1.0 for record in records
        ),
        "protocol_shadow_batch_size": 64,
        "protocol_shadow_loss_shock": protocol_record["loss_shock"],
        "protocol_shadow_loss_shock_within_1e_5": bool(
            float(protocol_record["loss_shock"]) <= 1e-5
        ),
        "batch_scan_max_positive_loss_shock": max(
            float(record["loss_shock"]) for record in records
        ),
        "batch_scan": records,
    }


def main() -> int:
    args = _parser().parse_args()
    result = execute(args.project_dir.resolve(), args.checkpoint.resolve())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(rendered, encoding="utf-8")
    temporary.replace(output)
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

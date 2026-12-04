#!/usr/bin/env python3
"""Exercise repeated trained WIDEN/PRUNE round trips and audit live CUDA memory."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, cast

import torch
from neurodev.tasks.fashion_mnist import FashionMNISTRepository
from torch import Tensor

from neurodev_phase2.development.actions import PruneKind, StructuralAction
from neurodev_phase2.development.engine import StructuralEngine, StructuralSafetyKernel
from neurodev_phase2.development.identity import initial_snapshot
from neurodev_phase2.development.proposals import MutationProposal
from neurodev_phase2.development.transaction import OrganismState
from neurodev_phase2.models.dynamic_mlp import DynamicMLP
from neurodev_phase2.morphisms.compaction import parameter_count
from neurodev_phase2.morphisms.optimizer_transfer import assert_optimizer_coverage


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path.cwd())
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, Tensor) and isinstance(right, Tensor):
        return bool(torch.equal(left.cpu(), right.cpu()))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _equal(left_item, right_item)
            for left_item, right_item in zip(left, right, strict=True)
        )
    return bool(left == right)


def _cpu_clone(value: Any) -> Any:
    if isinstance(value, Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    return value


def _allocated(device: torch.device) -> int:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    return int(torch.cuda.memory_allocated(device))


def execute(project_dir: Path, checkpoint: Path, cycles: int) -> dict[str, Any]:
    if cycles < 2:
        raise ValueError("cycles must be at least two")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the GPU cycle audit")
    device = torch.device("cuda")
    payload = cast(
        dict[str, Any], torch.load(checkpoint, map_location="cpu", weights_only=False)
    )
    model = DynamicMLP(784, 128, 10, second_hidden_width=64).to(device)
    model.load_state_dict(payload["model"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters())
    optimizer.load_state_dict(payload["optimizer"])
    state = OrganismState(
        model=model,
        optimizer=optimizer,
        architecture=initial_snapshot(model, ("hidden",)),
        global_step=int(payload["global_step"]),
    )
    engine = StructuralEngine(
        state,
        StructuralSafetyKernel(
            hard_parameter_cap=1_500_000,
            cpu_float64_tolerance=1e-8,
            float32_tolerance=5e-4,
            float32_relative_tolerance=5e-5,
            max_loss_shock=1e-5,
        ),
    )
    repository = FashionMNISTRepository(
        project_dir / "../phase1/data/fashion-mnist",
        project_dir / "../phase1/data/fashion-mnist/splits/seed_20260819.json",
    )
    validation = repository.dataset("validation")
    examples = [validation[index] for index in range(64)]
    observations = torch.stack([item[0] for item in examples]).to(device)
    targets = torch.stack([item[1] for item in examples]).to(device)
    initial_tensors = {
        name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
    }
    initial_optimizer = _cpu_clone(optimizer.state_dict())
    with torch.inference_mode():
        initial_logits = model(observations).detach().clone()
    # From here the engine is the sole owner. Local references would keep the original
    # trained organism alive after the first commit and mimic a one-time 34 MiB leak.
    del model, optimizer, state
    baseline_memory = _allocated(device)
    observations_by_cycle: list[dict[str, Any]] = []
    all_committed = True
    for cycle in range(cycles):
        widened = engine.mutate(
            MutationProposal(
                f"gpu-cycle-widen-{cycle}",
                StructuralAction.WIDEN,
                "hidden",
                new_size=160,
            ),
            observations,
            targets,
        )
        pruned = engine.mutate(
            MutationProposal(
                f"gpu-cycle-prune-{cycle}",
                StructuralAction.PRUNE,
                "hidden",
                prune_kind=PruneKind.EXACT_MERGE,
            ),
            observations,
            targets,
        )
        all_committed = all_committed and widened.committed and pruned.committed
        assert_optimizer_coverage(engine.state.optimizer, engine.state.model)
        with torch.inference_mode():
            logits = engine.state.model(observations)
        observations_by_cycle.append(
            {
                "cycle": cycle + 1,
                "widen_committed": widened.committed,
                "prune_committed": pruned.committed,
                "active_parameters": parameter_count(engine.state.model),
                "architecture_version": engine.state.architecture.architecture_version,
                "max_abs_logit_delta_from_initial": float(
                    (logits - initial_logits).abs().max()
                ),
                "vram_allocated_bytes": _allocated(device),
            }
        )

    final_tensors = engine.state.model.state_dict()
    model_tensors_exact = all(
        torch.equal(initial_tensors[name], tensor.detach().cpu())
        for name, tensor in final_tensors.items()
    )
    optimizer_state_exact = _equal(initial_optimizer, engine.state.optimizer.state_dict())
    memory_values = [int(item["vram_allocated_bytes"]) for item in observations_by_cycle]
    memory_delta = memory_values[-1] - memory_values[0]
    maximum_delta = max(
        float(item["max_abs_logit_delta_from_initial"])
        for item in observations_by_cycle
    )
    tolerance_bytes = 2 * 2**20
    passed = (
        all_committed
        and model_tensors_exact
        and optimizer_state_exact
        and maximum_delta <= 5e-4
        and memory_delta <= tolerance_bytes
    )
    return {
        "status": "PASSED" if passed else "FAILED",
        "device": torch.cuda.get_device_name(device),
        "checkpoint": str(checkpoint),
        "cycles": cycles,
        "transactions": cycles * 2,
        "all_transactions_committed": all_committed,
        "model_tensors_exact_after_all_cycles": model_tensors_exact,
        "optimizer_state_exact_after_all_cycles": optimizer_state_exact,
        "maximum_abs_logit_delta": maximum_delta,
        "baseline_vram_allocated_bytes": baseline_memory,
        "first_cycle_vram_allocated_bytes": memory_values[0],
        "last_cycle_vram_allocated_bytes": memory_values[-1],
        "cycle_memory_delta_bytes": memory_delta,
        "cycle_memory_span_bytes": max(memory_values) - min(memory_values),
        "leak_tolerance_bytes": tolerance_bytes,
        "observations": observations_by_cycle,
    }


def main() -> int:
    args = _parser().parse_args()
    result = execute(
        args.project_dir.resolve(), args.checkpoint.resolve(), int(args.cycles)
    )
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(rendered, encoding="utf-8")
    temporary.replace(output)
    print(rendered, end="")
    return 0 if result["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())

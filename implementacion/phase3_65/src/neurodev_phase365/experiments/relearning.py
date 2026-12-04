"""Tercera pasada: velocidad de recuperación desde memoria latente y dos controles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from neurodev_phase365.data import FamilyDataset, IndexBatchStream
from neurodev_phase365.experiments.acquisition import evaluate, load_config, load_families
from neurodev_phase365.io import load_checkpoint, read_json, write_json
from neurodev_phase365.models import HeterogeneousOrganism, build_from_architecture, clone_model

ARMS = ("RETAINED", "SCRATCH_SMALL", "SCRATCH_SAME_ANATOMY")
FRACTIONS = (0.90, 0.95, 1.00)


def execute_relearning(
    registry_path: Path,
    output: Path,
    project: Path,
    device: torch.device,
    *,
    resume: bool,
) -> dict[str, Any]:
    registry = read_json(registry_path)
    config = load_config(project / "configs" / "canonical.json")
    families = load_families(config, project)
    sequence = [str(item) for item in config["sequence"]]
    payload: dict[str, Any]
    if resume and output.is_file():
        payload = read_json(output)
    else:
        payload = {"schema_version": "3.65.0", "split": "development", "results": {}}
    results = cast(dict[str, Any], payload["results"])
    for run_key, raw in sorted(cast(dict[str, Any], registry["runs"]).items()):
        entry = cast(dict[str, Any], raw)
        run = Path(str(entry["run_dir"]))
        retained, checkpoint = load_checkpoint(run / "final.pt", device)
        matrix = cast(list[list[float]], checkpoint["matrix"])
        for family_index, name in enumerate(sequence):
            key = f"{run_key}:{name}"
            if key in results:
                continue
            target = matrix[family_index][family_index]
            family = families[name]
            arms: dict[str, Any] = {}
            for arm_index, arm in enumerate(ARMS):
                seed = int(entry["seed"]) + 100_000 * (family_index + 1) + 1_000 * arm_index
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                if arm == "RETAINED":
                    model = clone_model(retained, device)
                elif arm == "SCRATCH_SAME_ANATOMY":
                    model = build_from_architecture(retained.architecture()).to(device)
                else:
                    model = _scratch_small(retained, device)
                arms[arm] = _train_until_recovered(model, family, target, config, device, seed)
            savings: dict[str, dict[str, int | None]] = {}
            retained_steps = cast(dict[str, int | None], arms["RETAINED"]["steps_to_fraction"])
            for control in ("SCRATCH_SMALL", "SCRATCH_SAME_ANATOMY"):
                control_steps = cast(dict[str, int | None], arms[control]["steps_to_fraction"])
                savings[control] = {}
                for fraction in retained_steps:
                    left, right = retained_steps[fraction], control_steps[fraction]
                    savings[control][fraction] = (
                        right - left if left is not None and right is not None else None
                    )
            results[key] = {
                "run_key": run_key,
                "seed": entry["seed"],
                "condition": entry["condition"],
                "family": name,
                "reference_best": target,
                "arms": arms,
                "step_savings_retained_vs_controls": savings,
            }
            write_json(output, payload)
            print(
                f"[3.65 relearn] {key} retained95="
                f"{arms['RETAINED']['steps_to_fraction']['0.95']}",
                flush=True,
            )
    return payload


def _train_until_recovered(
    model: HeterogeneousOrganism,
    family: FamilyDataset,
    reference: float,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    maximum = int(config["relearning_max_steps"])
    interval = int(config["relearning_interval"])
    batches = IndexBatchStream(family.indices("train"), int(config["batch_size"]), seed)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    steps: dict[str, int | None] = {f"{fraction:.2f}": None for fraction in FRACTIONS}
    curve: list[dict[str, float | int]] = []
    for step in range(0, maximum + 1):
        if step % interval == 0:
            metric = evaluate(model, family, "development", device).balanced_accuracy
            curve.append({"step": step, "balanced_accuracy": metric})
            for fraction in FRACTIONS:
                key = f"{fraction:.2f}"
                if steps[key] is None and metric >= fraction * reference:
                    steps[key] = step
            if all(value is not None for value in steps.values()):
                break
        if step == maximum:
            break
        indices = batches.next_indices()
        observations = family.observations(indices).to(device)
        targets = family.labels(indices).to(device)
        weights = family.partitions.class_weights.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(
            model(family.name, observations), targets, weight=weights
        )
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    return {
        "steps_to_fraction": steps,
        "curve": curve,
        "final_metric": curve[-1]["balanced_accuracy"],
        "parameters": model.active_parameters,
    }


def _scratch_small(
    reference: HeterogeneousOrganism, device: torch.device
) -> HeterogeneousOrganism:
    model = HeterogeneousOrganism(reference.latent_width, isolated=reference.isolated)
    for spec in reference.family_specs:
        model.add_family(spec.name, spec.input_features, spec.classes)
    return model.to(device)

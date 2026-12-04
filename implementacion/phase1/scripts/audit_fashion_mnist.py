#!/usr/bin/env python3
"""Audit real Fashion-MNIST data and run untrained CPU inference contracts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from neurodev.core.specs import OrganismSpec
from neurodev.models.cnn import build_cnn_seed_architecture
from neurodev.models.factory import build_organism
from neurodev.models.mlp import build_mlp_architecture
from neurodev.tasks.audit import audit_fashion_mnist
from neurodev.tasks.fashion_mnist import FashionMNISTRepository


def inference_contracts(repository: FashionMNISTRepository) -> dict[str, object]:
    torch.manual_seed(20260821)
    loader = DataLoader(repository.dataset("validation"), batch_size=16, shuffle=False)
    observations, _ = next(iter(loader))
    architectures = {
        "mlp_small": build_mlp_architecture("small"),
        "mlp_large": build_mlp_architecture("large"),
        "cnn_seed": build_cnn_seed_architecture(),
    }
    results: dict[str, object] = {}
    for name, architecture in architectures.items():
        organism = build_organism(OrganismSpec(f"audit_{name}", architecture))
        before = {
            parameter_name: parameter.detach().clone()
            for parameter_name, parameter in organism.named_parameters()
        }
        organism.eval()
        with torch.inference_mode():
            logits = organism(observations)
        if logits.shape != (16, 10) or not torch.isfinite(logits).all():
            raise ValueError(f"invalid inference output for {name}")
        if any(
            not torch.equal(parameter, before[parameter_name])
            for parameter_name, parameter in organism.named_parameters()
        ):
            raise RuntimeError(f"inference changed parameters for {name}")
        results[name] = {
            "parameters": organism.resources.params_total,
            "architecture_hash": architecture.architecture_hash,
            "input_shape": list(observations.shape),
            "output_shape": list(logits.shape),
            "finite": True,
            "weights_unchanged": True,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repository = FashionMNISTRepository(args.data_dir, args.split_manifest)
    report = audit_fashion_mnist(repository)
    report["untrained_cpu_inference"] = inference_contracts(repository)
    encoded = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(encoded, encoding="utf-8")
        temporary.replace(args.output)
    print(encoded, end="")


if __name__ == "__main__":
    main()


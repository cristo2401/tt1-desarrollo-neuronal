"""Reconstrucción de modelos y contenedor Organism común a todos los baselines."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from typing import cast

import torch
from torch import Tensor, nn

from neurodev.core.budget import ResourceUsage
from neurodev.core.protocols import SystemOutput, SystemSnapshot
from neurodev.core.specs import ArchitectureSpec, OrganismSpec
from neurodev.metrics.compute import estimate_forward_flops_per_sample


def build_model(spec: ArchitectureSpec) -> nn.Sequential:
    if spec.family not in {"mlp", "cnn"}:
        raise ValueError(f"unsupported architecture family {spec.family!r}")

    layers: OrderedDict[str, nn.Module] = OrderedDict()
    for module in spec.modules:
        attributes = module.attribute_map
        if module.module_type == "Flatten":
            layers[module.module_id] = nn.Flatten(start_dim=int(attributes.get("start_dim", 1)))
        elif module.module_type == "Linear":
            layers[module.module_id] = nn.Linear(
                int(attributes["in_features"]), int(attributes["out_features"])
            )
        elif module.module_type == "ReLU":
            layers[module.module_id] = nn.ReLU()
        elif module.module_type == "Conv2d":
            layers[module.module_id] = nn.Conv2d(
                int(attributes["in_channels"]),
                int(attributes["out_channels"]),
                kernel_size=int(attributes["kernel_size"]),
                stride=int(attributes["stride"]),
                padding=int(attributes["padding"]),
            )
        elif module.module_type == "MaxPool2d":
            layers[module.module_id] = nn.MaxPool2d(
                kernel_size=int(attributes["kernel_size"]),
                stride=int(attributes["stride"]),
            )
        else:
            raise ValueError(f"unsupported module type {module.module_type!r}")

    model = nn.Sequential(layers)
    expected_names = {
        parameter_name
        for module in spec.modules
        for parameter_name in module.parameter_names
    }
    actual_names = {name for name, _ in model.named_parameters()}
    if actual_names != expected_names:
        raise RuntimeError(
            f"parameter identity mismatch: expected {sorted(expected_names)}, "
            f"got {sorted(actual_names)}"
        )
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


class StaticOrganism(nn.Module):
    """NullGenome + fixed phenotype exposed through the future-proof system interface."""

    def __init__(self, spec: OrganismSpec) -> None:
        super().__init__()
        self.spec = spec
        self.model = build_model(spec.architecture)
        parameter_count = count_parameters(self.model)
        self.resources = ResourceUsage(
            params_total=parameter_count,
            params_active=parameter_count,
        )
        self.forward_flops_per_sample = estimate_forward_flops_per_sample(
            spec.architecture
        )

    @property
    def architecture_spec(self) -> ArchitectureSpec:
        return self.spec.architecture

    def forward(self, observations: Tensor) -> Tensor:
        return cast(Tensor, self.model(observations))

    def predict(self, observations: Tensor) -> SystemOutput:
        return SystemOutput(logits=self(observations), diagnostics={"structural_action": "NOOP"})

    def snapshot(self) -> SystemSnapshot:
        usage = replace(self.resources)
        return SystemSnapshot(
            architecture=self.architecture_spec,
            architecture_hash=self.architecture_spec.architecture_hash,
            resources=usage,
            global_step=self.resources.global_step,
        )

    def measure_device_memory(self) -> None:
        parameter = next(self.parameters(), None)
        if parameter is None or parameter.device.type != "cuda" or not torch.cuda.is_available():
            self.resources.vram_current_bytes = 0
            self.resources.vram_peak_bytes = 0
            return
        device = parameter.device
        self.resources.vram_current_bytes = torch.cuda.memory_allocated(device)
        self.resources.vram_peak_bytes = torch.cuda.max_memory_allocated(device)


def build_organism(spec: OrganismSpec) -> StaticOrganism:
    return StaticOrganism(spec)

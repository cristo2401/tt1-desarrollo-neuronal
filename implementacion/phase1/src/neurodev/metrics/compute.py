"""Estimaciones transparentes de costo para arquitecturas densas."""

from __future__ import annotations

from neurodev.core.specs import ArchitectureSpec


def estimate_forward_flops_per_sample(spec: ArchitectureSpec) -> int:
    """Count multiply+add as two FLOPs for each dense weight."""
    total = 0
    for module in spec.modules:
        if module.module_type == "Linear":
            attributes = module.attribute_map
            total += 2 * int(attributes["in_features"]) * int(attributes["out_features"])
        elif module.module_type == "Conv2d":
            attributes = module.attribute_map
            output_channels, output_height, output_width = module.output_shape
            total += (
                2
                * output_channels
                * output_height
                * output_width
                * int(attributes["in_channels"])
                * int(attributes["kernel_size"]) ** 2
            )
    return total


def throughput(samples_processed: int, wall_time_seconds: float) -> float:
    if samples_processed < 0 or wall_time_seconds < 0:
        raise ValueError("samples and wall time cannot be negative")
    if wall_time_seconds == 0:
        return 0.0
    return samples_processed / wall_time_seconds

"""Conversión del historial vital a filas serializables."""

from typing import Any

from neurodev_phase3.organism.lifecycle import LifecycleRegistry


def life_timeline(registry: LifecycleRegistry) -> list[dict[str, Any]]:
    return [event.to_dict() for event in registry.history]

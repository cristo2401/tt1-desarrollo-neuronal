"""Contrato tipado de un grupo de rutas compatibles."""

from __future__ import annotations

from dataclasses import dataclass

from neurodev_phase5.modules.registry import ModuleRegistry


@dataclass(frozen=True, slots=True)
class RouteGroupSpec:
    route_group_id: str
    module_ids: tuple[str, ...]
    router_id: str
    fusion_id: str

    def validate(self, registry: ModuleRegistry) -> None:
        if not 2 <= len(self.module_ids) <= 4:
            raise ValueError("route groups require between two and four branches")
        if len(set(self.module_ids)) != len(self.module_ids):
            raise ValueError("route group module IDs must be unique")
        specs = [registry.specs[module_id] for module_id in self.module_ids]
        reference_input = specs[0].signature.input_spec
        reference_output = specs[0].signature.output_spec
        for spec in specs[1:]:
            if not reference_input.compatible_with(spec.signature.input_spec):
                raise ValueError("route group input signatures differ")
            if not reference_output.compatible_with(spec.signature.output_spec):
                raise ValueError("route group output signatures differ")

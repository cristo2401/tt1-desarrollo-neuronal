"""Datos autosuficientes para las visualizaciones obligatorias de Phase 5."""

from __future__ import annotations

from dataclasses import asdict

from neurodev_phase5.metrics.morphology import AnatomySnapshot
from neurodev_phase5.metrics.specialization import ModuleTaskContribution
from neurodev_phase5.routing.diagnostics import RoutingDiagnostics


def typed_anatomy(snapshot: AnatomySnapshot) -> dict[str, object]:
    return {
        "anatomy_id": snapshot.anatomy_id,
        "nodes": [
            {"module_id": module_id, "module_type": module_type}
            for module_id, module_type in snapshot.node_types
        ],
        "edges": [
            {"source": source, "target": target} for source, target in snapshot.edges
        ],
        "route_groups": [
            {"route_group_id": group_id, "module_ids": modules}
            for group_id, modules in snapshot.route_groups
        ],
        "metabolism": asdict(snapshot.descriptor),
    }


def module_task_heatmap(
    contributions: tuple[ModuleTaskContribution, ...],
) -> dict[str, object]:
    modules = sorted({item.module_id for item in contributions})
    tasks = sorted({item.task_id for item in contributions})
    lookup = {
        (item.module_id, item.task_id): item.contribution for item in contributions
    }
    return {
        "modules": modules,
        "tasks": tasks,
        "values": [
            [lookup.get((module_id, task_id), 0.0) for task_id in tasks]
            for module_id in modules
        ],
    }


def route_window(diagnostics: RoutingDiagnostics) -> dict[str, object]:
    return asdict(diagnostics)

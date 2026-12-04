"""Checkpoint seguro de anatomía, parámetros persistentes, router y schedulers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from neurodev_phase5.development.history_planner import HistoryMorphogenesisPlanner
from neurodev_phase5.graph.typed_dag import TypedDAG
from neurodev_phase5.routing.base import RoutingCondition
from neurodev_phase5.routing.router import ContextRouter, RouterConfig
from neurodev_phase5.routing.scheduler import RouteScheduler


@dataclass(slots=True)
class Phase5Runtime:
    graph: TypedDAG
    modules: nn.ModuleDict
    router: ContextRouter
    route_scheduler: RouteScheduler
    development_planner: HistoryMorphogenesisPlanner
    optimizer_state: dict[str, Any] | None


def save_phase5_checkpoint(
    path: Path,
    runtime: Phase5Runtime,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    config = runtime.router.config
    payload = {
        "schema_version": "1.0.0",
        "graph": runtime.graph.state_dict(),
        "module_state": runtime.modules.state_dict(),
        "router_config": {
            "branches": config.branches,
            "input_dimension": config.input_dimension,
            "temperature": config.temperature,
            "top_k": config.top_k,
            "flops_budget": config.flops_budget,
            "condition": config.condition.value,
        },
        "router_state": runtime.router.state_dict(),
        "route_scheduler": runtime.route_scheduler.state_dict(),
        "development_planner": runtime.development_planner.state_dict(),
        "optimizer_state": runtime.optimizer_state,
    }
    torch.save(payload, path)


def load_phase5_checkpoint(path: Path) -> Phase5Runtime:
    payload = cast(
        dict[str, Any], torch.load(path, map_location="cpu", weights_only=True)
    )
    if payload["schema_version"] != "1.0.0":
        raise ValueError("Phase 5 checkpoint schema mismatch")
    graph = TypedDAG.from_state_dict(payload["graph"])
    modules = nn.ModuleDict(
        {module_id: graph.registry.build(module_id) for module_id in graph.nodes}
    )
    modules.load_state_dict(payload["module_state"])
    raw_config = payload["router_config"]
    router = ContextRouter(
        RouterConfig(
            branches=int(raw_config["branches"]),
            input_dimension=int(raw_config["input_dimension"]),
            temperature=float(raw_config["temperature"]),
            top_k=int(raw_config["top_k"]),
            flops_budget=int(raw_config["flops_budget"]),
            condition=RoutingCondition(raw_config["condition"]),
        )
    )
    router.load_state_dict(payload["router_state"])
    scheduler = RouteScheduler(int(payload["route_scheduler"]["seed"]))
    scheduler.load_state_dict(payload["route_scheduler"])
    planner = HistoryMorphogenesisPlanner.from_state_dict(
        payload["development_planner"]
    )
    return Phase5Runtime(
        graph,
        modules,
        router,
        scheduler,
        planner,
        payload["optimizer_state"],
    )

"""Contratos centrales de Phase 1."""

from neurodev.core.budget import BudgetSpec, BudgetViolation, ResourceUsage
from neurodev.core.events import Event, EventType
from neurodev.core.safety import SafetyKernel
from neurodev.core.specs import ArchitectureSpec, OrganismSpec, RunSpec, TaskSpec

__all__ = [
    "ArchitectureSpec",
    "BudgetSpec",
    "BudgetViolation",
    "Event",
    "EventType",
    "OrganismSpec",
    "ResourceUsage",
    "RunSpec",
    "SafetyKernel",
    "TaskSpec",
]


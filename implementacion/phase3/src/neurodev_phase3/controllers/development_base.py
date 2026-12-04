"""Interfaz común para controladores de desarrollo."""

from __future__ import annotations

from typing import Protocol

from neurodev_phase3.controllers.actions import DevelopmentDecision
from neurodev_phase3.organism.diagnostics import DiagnosticSnapshot
from neurodev_phase3.organism.lifecycle import LifecycleRegistry


class DevelopmentController(Protocol):
    def decide(
        self, diagnostics: DiagnosticSnapshot, lifecycle: LifecycleRegistry
    ) -> DevelopmentDecision: ...

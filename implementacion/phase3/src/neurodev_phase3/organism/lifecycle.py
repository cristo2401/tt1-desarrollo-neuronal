"""Máquina de estados vitales con transiciones cerradas y auditables."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from neurodev_phase3.organism.module_state import PlasticModule


class ModuleLifecycleState(StrEnum):
    BIRTH = "BIRTH"
    IMMATURE = "IMMATURE"
    MATURE = "MATURE"
    DORMANT = "DORMANT"
    DEAD = "DEAD"


VALID_TRANSITIONS = {
    ModuleLifecycleState.BIRTH: {ModuleLifecycleState.IMMATURE},
    ModuleLifecycleState.IMMATURE: {ModuleLifecycleState.MATURE},
    ModuleLifecycleState.MATURE: {ModuleLifecycleState.DORMANT},
    ModuleLifecycleState.DORMANT: {
        ModuleLifecycleState.MATURE,
        ModuleLifecycleState.DEAD,
    },
    ModuleLifecycleState.DEAD: set(),
}


@dataclass(frozen=True, slots=True)
class LifecycleEvent:
    module_id: str
    previous_state: ModuleLifecycleState | None
    new_state: ModuleLifecycleState
    global_step: int
    reason_codes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "module_id": self.module_id,
            "previous_state": (
                self.previous_state.value if self.previous_state is not None else None
            ),
            "new_state": self.new_state.value,
            "global_step": self.global_step,
            "reason_codes": self.reason_codes,
        }


class LifecycleRegistry:
    def __init__(self) -> None:
        self.modules: dict[str, PlasticModule] = {}
        self.history: list[LifecycleEvent] = []
        self.retired_ids: set[str] = set()

    def birth(
        self,
        *,
        module_id: str,
        module_type: str,
        parent_module_ids: tuple[str, ...],
        birth_mutation_id: str,
        birth_step: int,
        unit_ids: tuple[str, ...],
        parameter_ids: tuple[str, ...],
        protected: bool = False,
        runtime_path: str | None = None,
        cohort_indices: tuple[int, ...] = (),
        reason_codes: tuple[str, ...] = (),
    ) -> PlasticModule:
        if module_id in self.modules or module_id in self.retired_ids:
            raise ValueError("module IDs are persistent and cannot be reused")
        module = PlasticModule(
            module_id=module_id,
            module_type=module_type,
            parent_module_ids=parent_module_ids,
            birth_mutation_id=birth_mutation_id,
            birth_step=birth_step,
            unit_ids=unit_ids,
            parameter_ids=parameter_ids,
            lifecycle_state=ModuleLifecycleState.BIRTH.value,
            protected=protected,
            runtime_path=runtime_path,
            cohort_indices=cohort_indices,
            reason_born=reason_codes,
        )
        self.modules[module_id] = module
        self.history.append(
            LifecycleEvent(module_id, None, ModuleLifecycleState.BIRTH, birth_step, reason_codes)
        )
        self.transition(
            module_id,
            ModuleLifecycleState.IMMATURE,
            birth_step,
            ("BIRTH_COMMITTED",),
        )
        return module

    def transition(
        self,
        module_id: str,
        target: ModuleLifecycleState,
        global_step: int,
        reason_codes: tuple[str, ...],
    ) -> PlasticModule:
        module = self.modules[module_id]
        current = ModuleLifecycleState(module.lifecycle_state)
        if target not in VALID_TRANSITIONS[current]:
            raise ValueError(f"invalid lifecycle transition {current.value} -> {target.value}")
        if module.protected and target in {ModuleLifecycleState.DORMANT, ModuleLifecycleState.DEAD}:
            raise ValueError("protected modules cannot become dormant or dead")
        module.lifecycle_state = target.value
        module.active = target not in {ModuleLifecycleState.DORMANT, ModuleLifecycleState.DEAD}
        if target is ModuleLifecycleState.DORMANT:
            module.dormant_since_step = global_step
        elif target is ModuleLifecycleState.MATURE:
            module.dormant_since_step = None
        elif target is ModuleLifecycleState.DEAD:
            self.retired_ids.add(module_id)
        self.history.append(LifecycleEvent(module_id, current, target, global_step, reason_codes))
        return module

    def mature_if_ready(
        self,
        module_id: str,
        global_step: int,
        minimum_age: int,
        minimum_windows: int,
    ) -> bool:
        module = self.modules[module_id]
        if ModuleLifecycleState(module.lifecycle_state) is not ModuleLifecycleState.IMMATURE:
            return False
        if global_step - module.birth_step < minimum_age:
            return False
        if module.diagnostic_windows < minimum_windows:
            return False
        self.transition(module_id, ModuleLifecycleState.MATURE, global_step, ("MATURE_READY",))
        return True

    def mark_dormant(self, module_id: str, global_step: int, reasons: tuple[str, ...]) -> None:
        self.transition(module_id, ModuleLifecycleState.DORMANT, global_step, reasons)

    def reactivate(self, module_id: str, global_step: int, reasons: tuple[str, ...]) -> None:
        self.transition(module_id, ModuleLifecycleState.MATURE, global_step, reasons)

    def mark_dead(self, module_id: str, global_step: int, reasons: tuple[str, ...]) -> None:
        self.transition(module_id, ModuleLifecycleState.DEAD, global_step, reasons)

    def age(self, module_id: str, global_step: int) -> int:
        return global_step - self.modules[module_id].birth_step

    def state_dict(self) -> dict[str, Any]:
        return {
            "modules": {module_id: module.to_dict() for module_id, module in self.modules.items()},
            "history": [event.to_dict() for event in self.history],
            "retired_ids": sorted(self.retired_ids),
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> LifecycleRegistry:
        registry = cls()
        for module_id, module_payload in payload["modules"].items():
            registry.modules[module_id] = PlasticModule(**module_payload)
        registry.history = [
            LifecycleEvent(
                module_id=item["module_id"],
                previous_state=(
                    ModuleLifecycleState(item["previous_state"])
                    if item["previous_state"] is not None
                    else None
                ),
                new_state=ModuleLifecycleState(item["new_state"]),
                global_step=int(item["global_step"]),
                reason_codes=tuple(item["reason_codes"]),
            )
            for item in payload["history"]
        ]
        registry.retired_ids = set(payload["retired_ids"])
        return registry

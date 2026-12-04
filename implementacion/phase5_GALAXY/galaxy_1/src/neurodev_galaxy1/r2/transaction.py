"""Double-buffer structural transactions with exact parent preservation."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Self

import torch
from torch import Tensor, nn

from .integrity import RNGSnapshot, capture_rng_state, deep_clone, restore_rng_state, state_sha256
from .verify import VerifiedProgram


class TransactionIntegrityError(RuntimeError):
    """The parent or rollback state changed unexpectedly."""


@dataclass(slots=True)
class RuntimeBundle:
    verified: VerifiedProgram
    model: nn.Module
    optimizer: torch.optim.Optimizer
    state: dict[str, Tensor] = field(default_factory=dict)
    cursor: dict[str, int] = field(default_factory=dict)
    generators: dict[str, torch.Generator] = field(default_factory=dict)
    audit: list[dict[str, Any]] = field(default_factory=list)
    scheduler: Any | None = None
    scaler: Any | None = None
    additional: dict[str, Any] = field(default_factory=dict)

    def sha256(self) -> str:
        return state_sha256(
            {
                "program_sha256": self.verified.program_sha256,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "state": self.state,
                "cursor": self.cursor,
                "generators": {
                    name: generator.get_state()
                    for name, generator in sorted(self.generators.items())
                },
                "audit": self.audit,
                "scheduler": _optional_state(self.scheduler),
                "scaler": _optional_state(self.scaler),
                "additional": {
                    name: _optional_state(component)
                    for name, component in sorted(self.additional.items())
                },
            }
        )

    def clone(self) -> RuntimeBundle:
        # A single deepcopy call preserves optimizer->cloned-parameter references.
        cloned = copy.deepcopy(self)
        if cloned.sha256() != self.sha256():
            raise TransactionIntegrityError("double-buffer clone changed bundle content")
        source_ids = {id(parameter) for parameter in self.model.parameters()}
        clone_ids = {id(parameter) for parameter in cloned.model.parameters()}
        if source_ids & clone_ids:
            raise TransactionIntegrityError(
                "double-buffer clone retained mutable parameter aliases"
            )
        return cloned


@dataclass(frozen=True, slots=True)
class TransactionEvent:
    event: str
    parent_sha256: str
    candidate_sha256: str
    result_sha256: str
    exact_parent: bool
    reason: str


class GalaxyTransaction:
    def __init__(self, parent: RuntimeBundle) -> None:
        self.parent = parent
        self.parent_sha256 = parent.sha256()
        self.rng: RNGSnapshot = capture_rng_state()
        self.candidate = parent.clone()
        self.closed = False

    def commit(self, *, reason: str = "accepted") -> tuple[RuntimeBundle, TransactionEvent]:
        if self.closed:
            raise RuntimeError("transaction is already closed")
        if self.parent.sha256() != self.parent_sha256:
            raise TransactionIntegrityError("parent changed while candidate was in shadow")
        candidate_hash = self.candidate.sha256()
        self.closed = True
        return self.candidate, TransactionEvent(
            "COMMIT",
            self.parent_sha256,
            candidate_hash,
            candidate_hash,
            exact_parent=True,
            reason=reason,
        )

    def rollback(self, *, reason: str = "rejected") -> tuple[RuntimeBundle, TransactionEvent]:
        if self.closed:
            raise RuntimeError("transaction is already closed")
        candidate_hash = self.candidate.sha256()
        restore_rng_state(self.rng)
        observed_parent = self.parent.sha256()
        exact = observed_parent == self.parent_sha256
        self.closed = True
        if not exact:
            raise TransactionIntegrityError("rollback did not preserve the exact parent")
        return self.parent, TransactionEvent(
            "ROLLBACK",
            self.parent_sha256,
            candidate_hash,
            observed_parent,
            exact_parent=True,
            reason=reason,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if not self.closed:
            self.rollback(reason="exception" if exc is not None else "implicit_rejection")


def _optional_state(component: Any | None) -> Any:
    if component is None:
        return None
    if hasattr(component, "state_dict"):
        return deep_clone(component.state_dict())
    return deep_clone(component)

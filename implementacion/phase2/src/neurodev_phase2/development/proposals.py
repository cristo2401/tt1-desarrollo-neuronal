"""Propuestas serializables provenientes solo de un schedule externo."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from neurodev.observability.hashing import canonical_sha256

from neurodev_phase2.development.actions import (
    DuplicateSelection,
    OptimizerPolicy,
    PruneKind,
    StructuralAction,
    WidenInitialization,
)


@dataclass(frozen=True, slots=True)
class MutationProposal:
    mutation_id: str
    action: StructuralAction
    target_module_id: str | None = None
    new_size: int | None = None
    indices: tuple[int, ...] = ()
    selection: DuplicateSelection = DuplicateSelection.ROUND_ROBIN
    seed: int = 0
    prune_kind: PruneKind = PruneKind.PHYSICAL
    optimizer_policy: OptimizerPolicy = OptimizerPolicy.ZERO_NEW_MOMENTS
    widen_initialization: WidenInitialization = WidenInitialization.FUNCTION_PRESERVING
    source: str = "EXTERNAL_FIXED_SCHEDULE"

    def __post_init__(self) -> None:
        if not self.mutation_id:
            raise ValueError("mutation_id cannot be empty")
        if self.source != "EXTERNAL_FIXED_SCHEDULE":
            raise ValueError("Phase 2 forbids learned or endogenous decision sources")
        if self.action is StructuralAction.WIDEN and self.new_size is None:
            raise ValueError("WIDEN requires new_size")
        if self.selection is DuplicateSelection.FIXED_INDICES and not self.indices:
            raise ValueError("FIXED_INDICES requires indices")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def proposal_hash(self) -> str:
        return canonical_sha256(self)

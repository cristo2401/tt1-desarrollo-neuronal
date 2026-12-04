"""Planificador determinista read-only para auditar presión historia→tipo de módulo."""

from __future__ import annotations

import random
from typing import Any

from neurodev_phase5.development.typed_actions import (
    TypedActionProposal,
    TypedDevelopmentAction,
)
from neurodev_phase5.genome.decoder import decode_genome_v2
from neurodev_phase5.genome.representation import GenomeV2
from neurodev_phase5.graph.typed_dag import TypedDAG
from neurodev_phase5.modules.primitives import ModuleKind
from neurodev_phase5.modules.registry import sequence_module_spec

_NEED_KIND = {
    "LOCAL": ModuleKind.CONV1D,
    "LOCAL_MOTIF": ModuleKind.CONV1D,
    "DELAYED": ModuleKind.GRU_LITE,
    "TEMPORAL": ModuleKind.STATE_CELL,
    "DELAYED_CUE": ModuleKind.GRU_LITE,
    "DISTANT": ModuleKind.ATTENTION_LITE,
    "RELATIONAL": ModuleKind.ATTENTION_LITE,
    "DISTANT_MATCH": ModuleKind.ATTENTION_LITE,
    "GLOBAL": ModuleKind.RESIDUAL,
    "GLOBAL_COMBINATION": ModuleKind.MLP,
}


class HistoryMorphogenesisPlanner:
    def __init__(self, genome: GenomeV2, seed: int, dimension: int = 16) -> None:
        self.genome = genome
        self.seed = seed
        self.dimension = dimension
        self._rng = random.Random(seed)
        self.step = 0
        self.actions: list[TypedActionProposal] = []

    def next_action(self, need: str, current_parameters: int) -> TypedActionProposal:
        normalized = need.upper()
        if normalized not in _NEED_KIND:
            raise ValueError(f"unknown structural need: {need}")
        kind = _NEED_KIND[normalized]
        profile = decode_genome_v2(self.genome).module
        size = profile.trial_module_size
        jitter = self._rng.randrange(3)
        estimate = current_parameters + size * self.dimension * (2 + jitter)
        proposal = TypedActionProposal(
            TypedDevelopmentAction.ADD_TYPED_MODULE,
            f"site-{self.step:03d}",
            kind,
            size,
            ("HISTORY_SPECIFIC_PRESSURE", normalized, "TRIAL_FIRST"),
            estimate,
        )
        self.step += 1
        self.actions.append(proposal)
        return proposal

    def develop(self, history: tuple[str, ...]) -> TypedDAG:
        graph = TypedDAG()
        base = sequence_module_spec("module-000-base", ModuleKind.MLP, dimension=self.dimension)
        graph.add_node(base)
        previous = base.module_id
        parameters = base.signature.cost.parameters
        for index, need in enumerate(history, start=1):
            proposal = self.next_action(need, parameters)
            if not proposal.feasible():
                continue
            kind = proposal.module_kind
            if kind is None:
                raise RuntimeError("typed module action did not select a module kind")
            module_id = f"module-{index:03d}-{kind.value.lower()}"
            spec = sequence_module_spec(
                module_id, kind, dimension=self.dimension
            )
            graph.add_node(spec)
            graph.commit_edge(graph.propose_edge(previous, module_id))
            previous = module_id
            parameters += spec.signature.cost.parameters
        return graph

    def state_dict(self) -> dict[str, Any]:
        return {
            "genome": self.genome.to_dict(),
            "seed": self.seed,
            "dimension": self.dimension,
            "rng_state": self._rng.getstate(),
            "step": self.step,
            "actions": [
                {
                    "action": action.action.value,
                    "target_id": action.target_id,
                    "module_kind": action.module_kind.value if action.module_kind else None,
                    "size": action.size,
                    "reason_codes": action.reason_codes,
                    "expected_parameters_after": action.expected_parameters_after,
                }
                for action in self.actions
            ],
        }

    @classmethod
    def from_state_dict(cls, payload: dict[str, Any]) -> HistoryMorphogenesisPlanner:
        planner = cls(
            GenomeV2.from_dict(payload["genome"]),
            int(payload["seed"]),
            int(payload["dimension"]),
        )
        planner._rng.setstate(payload["rng_state"])
        planner.step = int(payload["step"])
        planner.actions = [
            TypedActionProposal(
                TypedDevelopmentAction(item["action"]),
                item["target_id"],
                ModuleKind(item["module_kind"]) if item["module_kind"] else None,
                int(item["size"]),
                tuple(str(value) for value in item["reason_codes"]),
                int(item["expected_parameters_after"]),
            )
            for item in payload["actions"]
        ]
        return planner

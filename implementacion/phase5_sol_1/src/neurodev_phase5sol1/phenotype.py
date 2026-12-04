"""Fenotipo fresco e implantacion residual neutral desde un genoma heredable."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Final

import torch
from neurodev_phase5sol.primitives import PrimitiveBatch
from torch import Tensor, nn
from torch.nn import functional

from .contracts import MODEL_DIMENSION, EpisodicMemoryState, SkillKind
from .genome import GenomeExpression, HeritableManifest, LearnedGenome

IMPLANTATION_PLAN_SCHEMA: Final = "phase5-sol1-implantation-plan-v1"


@dataclass(frozen=True, slots=True)
class ImplantationPlan:
    """Secuencia estructural explicita, sin etiquetas semanticas del entorno."""

    skills: tuple[SkillKind, ...] = ()
    schema: str = IMPLANTATION_PLAN_SCHEMA

    def __post_init__(self) -> None:
        if self.schema != IMPLANTATION_PLAN_SCHEMA:
            raise ValueError(f"unsupported implantation plan schema: {self.schema}")
        if len(set(self.skills)) != len(self.skills):
            raise ValueError("implantation plans cannot repeat a resident skill")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": self.schema,
            "skills": [skill.value for skill in self.skills],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ImplantationPlan:
        if set(payload) != {"schema", "skills"}:
            raise ValueError("implantation plan keys mismatch")
        raw_skills = payload["skills"]
        if not isinstance(raw_skills, list) or not all(
            isinstance(skill, str) for skill in raw_skills
        ):
            raise TypeError("implantation plan skills must be a list of strings")
        schema = payload["schema"]
        if not isinstance(schema, str):
            raise TypeError("implantation plan schema must be a string")
        return cls(
            skills=tuple(SkillKind(skill) for skill in raw_skills),
            schema=schema,
        )

    def sha256(self) -> str:
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PhenotypeOutput:
    logits: Tensor
    hidden: Tensor
    base_hidden: Tensor
    expressions: tuple[GenomeExpression, ...]
    next_memory: EpisodicMemoryState | None

    def __post_init__(self) -> None:
        if self.logits.ndim != 2 or not self.logits.is_floating_point():
            raise ValueError("phenotype logits must be floating [batch, outputs]")
        if (
            self.hidden.ndim != 3
            or self.hidden.shape[-2:] != (8, MODEL_DIMENSION)
            or self.hidden.shape != self.base_hidden.shape
        ):
            raise ValueError("phenotype hidden states must be [batch, 8, 48]")
        if self.logits.shape[0] != self.hidden.shape[0]:
            raise ValueError("logits and hidden states must share a batch")
        if not bool(torch.isfinite(self.logits).all()):
            raise ValueError("phenotype logits must be finite")
        if not bool(torch.isfinite(self.hidden).all()):
            raise ValueError("phenotype hidden states must be finite")


class FreshPhenotype(nn.Module):
    """Adapter y cabeza reinicializables; no registra ningun peso del genoma."""

    def __init__(self, output_dimension: int, *, adapter_dimension: int = 12) -> None:
        super().__init__()
        if output_dimension < 1:
            raise ValueError("output dimension must be positive")
        if not 1 <= adapter_dimension < MODEL_DIMENSION:
            raise ValueError("adapter dimension must lie in [1, 47]")
        self.output_dimension = output_dimension
        self.input_norm = nn.LayerNorm(MODEL_DIMENSION)
        self.adapter_down = nn.Linear(MODEL_DIMENSION, adapter_dimension)
        self.adapter_up = nn.Linear(adapter_dimension, MODEL_DIMENSION)
        self.head_norm = nn.LayerNorm(MODEL_DIMENSION)
        self.head = nn.Linear(MODEL_DIMENSION, output_dimension)

    def forward(
        self,
        batch: PrimitiveBatch,
        genome: LearnedGenome,
        plan: ImplantationPlan | None = None,
        memory_state: EpisodicMemoryState | None = None,
    ) -> PhenotypeOutput:
        selected = ImplantationPlan() if plan is None else plan
        genome.dna.assert_plan(selected.skills, batch)

        valid = batch.valid.unsqueeze(-1)
        masked = batch.values.masked_fill(~valid, 0.0)
        adapter_delta = self.adapter_up(functional.gelu(self.adapter_down(self.input_norm(masked))))
        base_hidden = torch.where(valid, batch.values + adapter_delta, batch.values)
        working = batch.with_values(base_hidden)

        expressions: list[GenomeExpression] = []
        current_memory = memory_state
        for kind in selected.skills:
            skill_memory = current_memory if kind is SkillKind.GATED_MEMORY else None
            expression = genome.express(kind, working, skill_memory)
            candidate = working.values + expression.expressed_delta
            values = torch.where(valid, candidate, working.values)
            working = working.with_values(values)
            expressions.append(expression)
            if expression.next_memory is not None and bool(
                (expression.gain.detach() != 0.0).item()
            ):
                current_memory = expression.next_memory

        pooled = working.masked_mean(working.values)
        logits = self.head(self.head_norm(pooled))
        return PhenotypeOutput(
            logits=logits,
            hidden=working.values,
            base_hidden=base_hidden,
            expressions=tuple(expressions),
            next_memory=current_memory,
        )


class GenomePhenotypeOrganism(nn.Module):
    """Composicion conveniente con particion de parametros verificable."""

    def __init__(self, genome: LearnedGenome, phenotype: FreshPhenotype) -> None:
        super().__init__()
        self.genome = genome
        self.phenotype = phenotype

    def forward(
        self,
        batch: PrimitiveBatch,
        plan: ImplantationPlan | None = None,
        memory_state: EpisodicMemoryState | None = None,
    ) -> PhenotypeOutput:
        return self.phenotype.forward(batch, self.genome, plan, memory_state)

    def parameter_groups(self) -> dict[str, tuple[nn.Parameter, ...]]:
        heritable = tuple(self.genome.parameters())
        fresh = tuple(self.phenotype.parameters())
        heritable_ids = {id(parameter) for parameter in heritable}
        fresh_ids = {id(parameter) for parameter in fresh}
        if heritable_ids & fresh_ids:
            raise RuntimeError("heritable and fresh parameter partitions overlap")
        all_ids = {id(parameter) for parameter in self.parameters()}
        if all_ids != heritable_ids | fresh_ids:
            raise RuntimeError("parameter partition does not cover the organism")
        return {"heritable": heritable, "fresh": fresh}

    def heritable_checkpoint(self) -> tuple[dict[str, Tensor], HeritableManifest]:
        return self.genome.export_heritable()

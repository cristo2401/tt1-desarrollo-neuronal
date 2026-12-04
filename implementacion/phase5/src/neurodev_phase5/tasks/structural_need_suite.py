"""Suite sintética reproducible con necesidades locales, temporales, distantes y globales."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import torch
from torch import Tensor


class StructuralNeed(StrEnum):
    LOCAL_MOTIF = "LOCAL_MOTIF"
    DELAYED_CUE = "DELAYED_CUE"
    DISTANT_MATCH = "DISTANT_MATCH"
    GLOBAL_COMBINATION = "GLOBAL_COMBINATION"
    MIXED_UNLABELED = "MIXED_UNLABELED"


@dataclass(frozen=True, slots=True)
class StructuralBatch:
    observations: Tensor
    targets: Tensor
    need_for_analysis_only: tuple[StructuralNeed, ...]
    task_id_given_to_model: bool = False


class StructuralNeedSuite:
    def __init__(self, seed: int, sequence_length: int = 16, dimension: int = 16) -> None:
        if sequence_length < 8 or dimension < 4:
            raise ValueError("suite requires T>=8 and D>=4")
        self.seed = seed
        self.sequence_length = sequence_length
        self.dimension = dimension

    def sample(self, need: StructuralNeed, batch_size: int = 16) -> StructuralBatch:
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        generator = torch.Generator(device="cpu").manual_seed(
            self.seed + list(StructuralNeed).index(need) * 10_000 + batch_size
        )
        if need is StructuralNeed.MIXED_UNLABELED:
            return self._mixed(generator, batch_size)
        observations, targets = self._one_need(generator, need, batch_size)
        return StructuralBatch(
            observations,
            targets,
            (need,) * batch_size,
            task_id_given_to_model=False,
        )

    def _one_need(
        self,
        generator: torch.Generator,
        need: StructuralNeed,
        batch_size: int,
    ) -> tuple[Tensor, Tensor]:
        observations = torch.randn(
            batch_size,
            self.sequence_length,
            self.dimension,
            generator=generator,
        ) * 0.1
        targets = torch.randint(0, 2, (batch_size,), generator=generator)
        if need is StructuralNeed.LOCAL_MOTIF:
            for index, target in enumerate(targets.tolist()):
                position = 3 + index % (self.sequence_length - 5)
                observations[index, position : position + 2, 0] = 1.0 if target else -1.0
        elif need is StructuralNeed.DELAYED_CUE:
            observations[:, 0, 0] = targets.float() * 2 - 1
            observations[:, 1:, 0] = 0.0
        elif need is StructuralNeed.DISTANT_MATCH:
            cue = torch.where(targets.bool(), torch.ones_like(targets), -torch.ones_like(targets))
            observations[:, 0, 0] = 1.0
            observations[:, -1, 0] = cue.float()
        elif need is StructuralNeed.GLOBAL_COMBINATION:
            targets = (observations[:, :, :4].sum(dim=(1, 2)) > 0).long()
        else:
            raise ValueError(f"unsupported individual need: {need}")
        return observations, targets

    def _mixed(
        self, generator: torch.Generator, batch_size: int
    ) -> StructuralBatch:
        needs = (
            StructuralNeed.LOCAL_MOTIF,
            StructuralNeed.DELAYED_CUE,
            StructuralNeed.DISTANT_MATCH,
            StructuralNeed.GLOBAL_COMBINATION,
        )
        observations: list[Tensor] = []
        targets: list[Tensor] = []
        analysis: list[StructuralNeed] = []
        for index in range(batch_size):
            need = needs[index % len(needs)]
            single_observation, single_target = self._one_need(generator, need, 1)
            observations.append(single_observation)
            targets.append(single_target)
            analysis.append(need)
        return StructuralBatch(
            torch.cat(observations),
            torch.cat(targets),
            tuple(analysis),
            task_id_given_to_model=False,
        )

"""StructuralNeedSuite estocástica para evidencia aprendida, sin task-ID.

La suite fundacional conserva sus lotes mínimos deterministas para tests mecánicos. Esta
variante genera un flujo reproducible por ``split`` y ``step`` y evita que las cuatro tareas
se reduzcan a leer el mismo escalar.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

import torch
from torch import Tensor

from neurodev_phase5.tasks.structural_need_suite import StructuralNeed


class SuitePartition(StrEnum):
    EVO = "T_EVO_P5"
    META = "T_META_P5"
    TEST = "T_TEST_P5"


@dataclass(frozen=True, slots=True)
class NeedVariant:
    need: StructuralNeed
    variant: int
    intensity: float = 1.0

    @property
    def task_id_for_analysis_only(self) -> str:
        return f"{self.need.value}:v{self.variant}:i{self.intensity:.2f}"


@dataclass(frozen=True, slots=True)
class LearnedStructuralBatch:
    observations: Tensor
    targets: Tensor
    need_for_analysis_only: StructuralNeed
    task_id_given_to_model: bool = False


HISTORIES: dict[str, tuple[StructuralNeed, ...]] = {
    "local": (
        StructuralNeed.LOCAL_MOTIF,
        StructuralNeed.LOCAL_MOTIF,
        StructuralNeed.GLOBAL_COMBINATION,
        StructuralNeed.LOCAL_MOTIF,
    ),
    "temporal": (
        StructuralNeed.DELAYED_CUE,
        StructuralNeed.DELAYED_CUE,
        StructuralNeed.GLOBAL_COMBINATION,
        StructuralNeed.DELAYED_CUE,
    ),
    "relational": (
        StructuralNeed.DISTANT_MATCH,
        StructuralNeed.GLOBAL_COMBINATION,
        StructuralNeed.DISTANT_MATCH,
        StructuralNeed.DISTANT_MATCH,
    ),
}


class LearnedStructuralNeedSuite:
    """Generador contrabalanceado con semillas y particiones disjuntas."""

    _PARTITION_OFFSET: ClassVar[dict[SuitePartition, int]] = {
        SuitePartition.EVO: 0,
        SuitePartition.META: 10_000_000,
        SuitePartition.TEST: 20_000_000,
    }

    def __init__(self, seed: int, sequence_length: int = 24, dimension: int = 16) -> None:
        if sequence_length < 16 or dimension < 8:
            raise ValueError("learned suite requires T>=16 and D>=8")
        self.seed = int(seed)
        self.sequence_length = int(sequence_length)
        self.dimension = int(dimension)

    def sample(
        self,
        variant: NeedVariant,
        batch_size: int,
        *,
        partition: SuitePartition,
        step: int,
        device: torch.device | str = "cpu",
    ) -> LearnedStructuralBatch:
        if batch_size <= 0 or step < 0:
            raise ValueError("batch_size must be positive and step non-negative")
        need_index = list(StructuralNeed).index(variant.need)
        seed = (
            self.seed
            + self._PARTITION_OFFSET[partition]
            + 100_003 * need_index
            + 7_919 * variant.variant
            + 1_009 * step
            + batch_size
        )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        observations, targets = self._generate(variant, batch_size, generator)
        return LearnedStructuralBatch(
            observations.to(device),
            targets.to(device),
            variant.need,
            task_id_given_to_model=False,
        )

    def history(self, name: str, *, variant_offset: int = 0) -> tuple[NeedVariant, ...]:
        if name not in HISTORIES:
            raise ValueError(f"unknown history: {name}")
        return tuple(
            NeedVariant(need, variant_offset + index, 0.9 + 0.1 * (index % 3))
            for index, need in enumerate(HISTORIES[name])
        )

    def _generate(
        self,
        variant: NeedVariant,
        batch_size: int,
        generator: torch.Generator,
    ) -> tuple[Tensor, Tensor]:
        length = self.sequence_length
        dimension = self.dimension
        noise = 0.42 + 0.04 * (variant.variant % 3)
        observations = torch.randn(
            batch_size, length, dimension, generator=generator
        ) * noise
        labels = torch.arange(batch_size, dtype=torch.long) % 2
        permutation = torch.randperm(batch_size, generator=generator)
        labels = labels[permutation]
        amplitude = 2.2 * variant.intensity

        if variant.need is StructuralNeed.LOCAL_MOTIF:
            # Las dos clases contienen los mismos valores marginales; solo cambia el orden local.
            positive = torch.tensor((1.0, -1.0, 1.0)) * amplitude
            negative = torch.tensor((-1.0, 1.0, -1.0)) * amplitude
            for index, label in enumerate(labels.tolist()):
                position = 2 + int(
                    torch.randint(0, length - 5, (), generator=generator).item()
                )
                observations[index, position : position + 3, 0] = (
                    positive if label else negative
                )
                observations[index, position : position + 3, 1] = 1.4
        elif variant.need is StructuralNeed.DELAYED_CUE:
            cue = labels.float().mul(2).sub(1).mul(amplitude)
            observations[:, 0, 0] = cue
            observations[:, 0, 2] = 1.7
            # Distractores fuertes y contrabalanceados: el promedio no revela el cue.
            half = (length - 2) // 2
            distractors = torch.cat(
                (
                    torch.ones(batch_size, half),
                    -torch.ones(batch_size, length - 2 - half),
                ),
                dim=1,
            )
            for row in range(batch_size):
                order = torch.randperm(length - 2, generator=generator)
                observations[row, 1:-1, 0] = distractors[row, order] * amplitude
            observations[:, -1, 0] = 0.0
            observations[:, -1, 3] = 1.7
        elif variant.need is StructuralNeed.DISTANT_MATCH:
            # Dos pares key/value distantes y una consulta final. El contenido, no un task-ID,
            # indica cuál valor recuperar.
            left = torch.randint(0, 2, (batch_size,), generator=generator)
            right = torch.randint(0, 2, (batch_size,), generator=generator)
            query_left = torch.randint(0, 2, (batch_size,), generator=generator).bool()
            labels = torch.where(query_left, left, right)
            observations[:, 1, 0] = left.float().mul(2).sub(1) * amplitude
            right_position = length // 2
            observations[:, right_position, 0] = right.float().mul(2).sub(1) * amplitude
            observations[:, 1, 4] = 1.7
            observations[:, right_position, 4] = -1.7
            observations[:, -1, 4] = torch.where(query_left, 1.7, -1.7)
            observations[:, -1, 5] = 1.7
        elif variant.need is StructuralNeed.GLOBAL_COMBINATION:
            # Etiqueta derivada, no implantada: integración distribuida sobre toda la secuencia.
            score = observations[:, :, :4].sum(dim=(1, 2))
            labels = (score > score.median()).long()
            observations[:, :, 6] += 0.18 * variant.intensity
        else:
            raise ValueError("MIXED_UNLABELED se construye eligiendo una necesidad por lote")
        return observations, labels

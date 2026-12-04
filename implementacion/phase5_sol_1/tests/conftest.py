from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from neurodev_phase5sol.primitives import (
    PrimitiveBatch,
    PrimitiveLayout,
    PrimitiveRole,
    PrimitiveSource,
    primitive_batch,
)
from torch import Tensor

from neurodev_phase5sol1.contracts import (
    MODEL_DIMENSION,
    TOKEN_COUNT,
    canonical_coords,
)

BatchFactory = Callable[..., PrimitiveBatch]


@pytest.fixture
def batch_factory() -> BatchFactory:
    def make_batch(
        layout: PrimitiveLayout,
        *,
        batch_size: int = 2,
        values: Tensor | None = None,
        valid: Tensor | None = None,
    ) -> PrimitiveBatch:
        selected_values = (
            torch.randn(batch_size, TOKEN_COUNT, MODEL_DIMENSION) if values is None else values
        )
        source = (
            PrimitiveSource.VISION if layout is PrimitiveLayout.GRID else PrimitiveSource.TEMPORAL
        )
        return primitive_batch(
            selected_values,
            role=PrimitiveRole.PHENOTYPE,
            layout=layout,
            source_type=source,
            valid=valid,
            coords=canonical_coords(layout, selected_values.shape[0], like=selected_values),
        )

    return make_batch

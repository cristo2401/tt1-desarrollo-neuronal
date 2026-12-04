"""Import bridge for the isolated R2 core wheel and the development tree."""

from __future__ import annotations

from typing import TYPE_CHECKING

CORE_WHEEL_ACTIVE = False

if TYPE_CHECKING:
    from neurodev_galaxy1.r2 import (
        Axis,
        DType,
        InitKind,
        Layout,
        Node,
        Op,
        ParameterSpec,
        Program,
        ProgramBudget,
        StateSlotSpec,
        TensorType,
        VerifiedProgram,
        verify_program,
    )
    from neurodev_galaxy1.r2.eqsat import (
        EqualitySaturationAudit,
        evaluate_equality_saturation,
    )
    from neurodev_galaxy1.r2.ir import BATCH_SYMBOL, MODEL_DIMENSION, TOKEN_COUNT, attrs
    from neurodev_galaxy1.r2.runtime import ReferenceInterpreter
else:
    try:
        from neurodev_galaxy1_core import (
            Axis,
            DType,
            InitKind,
            Layout,
            Node,
            Op,
            ParameterSpec,
            Program,
            ProgramBudget,
            StateSlotSpec,
            TensorType,
            VerifiedProgram,
            verify_program,
        )
        from neurodev_galaxy1_core.eqsat import (
            EqualitySaturationAudit,
            evaluate_equality_saturation,
        )
        from neurodev_galaxy1_core.ir import BATCH_SYMBOL, MODEL_DIMENSION, TOKEN_COUNT, attrs
        from neurodev_galaxy1_core.runtime import ReferenceInterpreter

        CORE_WHEEL_ACTIVE = True
    except ImportError:
        from neurodev_galaxy1.r2 import (
            Axis,
            DType,
            InitKind,
            Layout,
            Node,
            Op,
            ParameterSpec,
            Program,
            ProgramBudget,
            StateSlotSpec,
            TensorType,
            VerifiedProgram,
            verify_program,
        )
        from neurodev_galaxy1.r2.eqsat import (
            EqualitySaturationAudit,
            evaluate_equality_saturation,
        )
        from neurodev_galaxy1.r2.ir import BATCH_SYMBOL, MODEL_DIMENSION, TOKEN_COUNT, attrs
        from neurodev_galaxy1.r2.runtime import ReferenceInterpreter

__all__ = [
    "BATCH_SYMBOL",
    "CORE_WHEEL_ACTIVE",
    "MODEL_DIMENSION",
    "TOKEN_COUNT",
    "Axis",
    "DType",
    "EqualitySaturationAudit",
    "InitKind",
    "Layout",
    "Node",
    "Op",
    "ParameterSpec",
    "Program",
    "ProgramBudget",
    "ReferenceInterpreter",
    "StateSlotSpec",
    "TensorType",
    "VerifiedProgram",
    "attrs",
    "evaluate_equality_saturation",
    "verify_program",
]

"""GALAXY.1-R2: certified physical substrate for neural programs.

The R2 namespace is intentionally separate from the retrospective v1 API.  Nothing
in this package exposes the sealed human expressivity programs used by the audit
harness.
"""

from .ir import (
    Axis,
    DType,
    InitKind,
    Layout,
    Node,
    Op,
    ParameterSpec,
    Program,
    StateSlotSpec,
    TensorType,
)
from .verify import ProgramBudget, VerifiedProgram, verify_program

__all__ = [
    "Axis",
    "DType",
    "InitKind",
    "Layout",
    "Node",
    "Op",
    "ParameterSpec",
    "Program",
    "ProgramBudget",
    "StateSlotSpec",
    "TensorType",
    "VerifiedProgram",
    "verify_program",
]

__version__ = "0.2.0"

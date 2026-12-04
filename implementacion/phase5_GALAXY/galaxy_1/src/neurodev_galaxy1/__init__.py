"""GALAXY.1 language package.

Legacy v1 symbols remain available lazily.  The lazy boundary lets the certified
R2 substrate load without importing the historical SOL benchmark dependency.
"""

from __future__ import annotations

from typing import Any

__all__ = ["GraphNode", "GraphOp", "ProgramBudget", "ProgramSpec", "ValueKind"]
__version__ = "0.2.0"


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(name)
    from .dsl import GraphNode, GraphOp, ProgramBudget, ProgramSpec, ValueKind

    values = {
        "GraphNode": GraphNode,
        "GraphOp": GraphOp,
        "ProgramBudget": ProgramBudget,
        "ProgramSpec": ProgramSpec,
        "ValueKind": ValueKind,
    }
    return values[name]

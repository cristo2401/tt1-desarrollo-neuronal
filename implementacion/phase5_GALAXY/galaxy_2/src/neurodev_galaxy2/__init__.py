"""GALAXY.2 causal program factory.

The package deliberately exposes no sealed human programs and no neural proposer.
"""

from .contracts import (
    AtlasStatus,
    RejectionReason,
    Rung,
    SearchBudget,
    SearchMethod,
    SearchStratum,
)

__all__ = [
    "AtlasStatus",
    "RejectionReason",
    "Rung",
    "SearchBudget",
    "SearchMethod",
    "SearchStratum",
]

__version__ = "0.1.0"

"""Same normative operations and per-node finite checks, one host sync per call.

No mixed precision, approximate math or changed program semantics. In particular,
an overflowing intermediate followed by tanh is still rejected, not hidden.
"""

import torch

from .r2_api import ReferenceInterpreter


class BatchedCheckInterpreter(ReferenceInterpreter):
    def forward(self, inputs, state=None, *, frozen=False, record_trace=False, require_finite=True):
        self._finite_flags = []
        self._collect_finite = require_finite
        try:
            result = super().forward(
                inputs, state, frozen=frozen, record_trace=record_trace, require_finite=False
            )
            if self._finite_flags and not bool(torch.stack(self._finite_flags).all()):
                raise FloatingPointError("program produced a nonfinite intermediate")
            return result
        finally:
            self._finite_flags = []
            self._collect_finite = False

    def _execute_node(self, node, values, external_input, state):
        result = super()._execute_node(node, values, external_input, state)
        if self._collect_finite and result.is_floating_point():
            self._finite_flags.append(torch.isfinite(result).all())
        return result

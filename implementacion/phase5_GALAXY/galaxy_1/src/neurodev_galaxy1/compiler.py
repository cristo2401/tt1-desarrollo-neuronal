"""Differentiable compiler for the bounded GALAXY.1 graph language."""

from __future__ import annotations

import math
from typing import cast

import torch
from neurodev_phase5sol.primitives import PrimitiveBatch, PrimitiveLayout
from neurodev_phase5sol1.contracts import validate_primitive_batch
from torch import Tensor, nn
from torch.nn import functional

from .dsl import CellOp, GraphNode, GraphOp, ProgramBudget, ProgramSpec, ScanCellSpec


class CompiledScanCell(nn.Module):
    def __init__(self, spec: ScanCellSpec) -> None:
        super().__init__()
        self.spec = spec
        self.projects = nn.ModuleDict()
        widths: dict[str, int] = {}
        for node in spec.nodes:
            if node.op in {CellOp.INPUT_TOKEN, CellOp.INPUT_STATE}:
                widths[node.name] = 48
            elif node.op is CellOp.PROJECT:
                input_width = widths[node.inputs[0]]
                output_width = cast(int, node.attr("out_width"))
                bias = cast(bool, node.attr("bias", True))
                self.projects[node.name] = nn.Linear(input_width, output_width, bias=bias)
                widths[node.name] = output_width
            else:
                widths[node.name] = widths[node.inputs[0]]

    def forward(self, token: Tensor, state: Tensor) -> Tensor:
        values: dict[str, Tensor] = {}
        for node in self.spec.nodes:
            if node.op is CellOp.INPUT_TOKEN:
                value = token
            elif node.op is CellOp.INPUT_STATE:
                value = state
            elif node.op is CellOp.PROJECT:
                value = self.projects[node.name](values[node.inputs[0]])
            elif node.op is CellOp.ADD:
                value = values[node.inputs[0]] + values[node.inputs[1]]
            elif node.op is CellOp.MULTIPLY:
                value = values[node.inputs[0]] * values[node.inputs[1]]
            elif node.op is CellOp.SIGMOID:
                value = torch.sigmoid(values[node.inputs[0]])
            elif node.op is CellOp.TANH:
                value = torch.tanh(values[node.inputs[0]])
            elif node.op is CellOp.ONE_MINUS:
                value = 1.0 - values[node.inputs[0]]
            else:  # pragma: no cover
                raise AssertionError(node.op)
            values[node.name] = value
        return values[self.spec.output]


class CompiledProgram(nn.Module):
    """A validated graph. Parameters are allocated only after static checks pass."""

    def __init__(self, spec: ProgramSpec, budget: ProgramBudget | None = None) -> None:
        super().__init__()
        self.spec = spec
        self.audit = spec.validate(ProgramBudget() if budget is None else budget)
        self.projects = nn.ModuleDict()
        self.norms = nn.ModuleDict()
        widths: dict[str, int] = {}
        for node in spec.nodes:
            if node.op is GraphOp.INPUT:
                widths[node.name] = 48
            elif node.op is GraphOp.NORM:
                width = widths[node.inputs[0]]
                self.norms[node.name] = nn.LayerNorm(width)
                widths[node.name] = width
            elif node.op is GraphOp.PROJECT:
                input_width = widths[node.inputs[0]]
                output_width = cast(int, node.attr("out_width"))
                bias = cast(bool, node.attr("bias", True))
                self.projects[node.name] = nn.Linear(input_width, output_width, bias=bias)
                widths[node.name] = output_width
            elif node.op is GraphOp.AGGREGATE:
                widths[node.name] = widths[node.inputs[1]]
            elif node.op in {GraphOp.POOL, GraphOp.BROADCAST}:
                widths[node.name] = widths[node.inputs[0]]
            elif node.op is GraphOp.QK_SCORE:
                widths[node.name] = 8
            else:
                widths[node.name] = widths[node.inputs[0]]
        self.cell = CompiledScanCell(spec.cell) if spec.cell is not None else None
        observed = sum(parameter.numel() for parameter in self.parameters())
        if observed != self.audit.parameter_count:
            raise RuntimeError(
                f"compiler parameter accounting mismatch: static={self.audit.parameter_count}, "
                f"observed={observed}"
            )

    def forward(self, batch: PrimitiveBatch) -> Tensor:
        validate_primitive_batch(batch)
        layout = PrimitiveLayout(int(batch.layout[0, 0].item()))
        if layout is not self.spec.layout:
            raise ValueError(
                f"program {self.spec.name} requires {self.spec.layout.name}, observed {layout.name}"
            )
        values: dict[str, Tensor] = {}
        for node in self.spec.nodes:
            values[node.name] = self._execute(node, values, batch)
        output = values[self.spec.output]
        if output.shape != batch.values.shape:
            raise RuntimeError("compiled program changed external [B,8,48] ABI")
        return output.masked_fill(~batch.valid.unsqueeze(-1), 0.0)

    def _execute(
        self,
        node: GraphNode,
        values: dict[str, Tensor],
        batch: PrimitiveBatch,
    ) -> Tensor:
        if node.op is GraphOp.INPUT:
            return batch.values.masked_fill(~batch.valid.unsqueeze(-1), 0.0)
        if node.op is GraphOp.NORM:
            return cast(Tensor, self.norms[node.name](values[node.inputs[0]]))
        if node.op is GraphOp.PROJECT:
            return cast(Tensor, self.projects[node.name](values[node.inputs[0]]))
        if node.op is GraphOp.ADD:
            return values[node.inputs[0]] + values[node.inputs[1]]
        if node.op is GraphOp.MULTIPLY:
            return values[node.inputs[0]] * values[node.inputs[1]]
        if node.op is GraphOp.SIGMOID:
            return torch.sigmoid(values[node.inputs[0]])
        if node.op is GraphOp.TANH:
            return torch.tanh(values[node.inputs[0]])
        if node.op is GraphOp.GELU:
            return functional.gelu(values[node.inputs[0]])
        if node.op is GraphOp.ONE_MINUS:
            return 1.0 - values[node.inputs[0]]
        if node.op is GraphOp.SHIFT:
            return _shift(values[node.inputs[0]], self.spec.layout, node)
        if node.op is GraphOp.QK_SCORE:
            heads = cast(int, node.attr("heads"))
            query = _split_heads(values[node.inputs[0]], heads)
            key = _split_heads(values[node.inputs[1]], heads)
            return torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.shape[-1])
        if node.op is GraphOp.MASK:
            allowed = _edge_mask(batch, cast(str, node.attr("mode")))
            minimum = torch.finfo(values[node.inputs[0]].dtype).min
            return values[node.inputs[0]].masked_fill(~allowed, minimum)
        if node.op is GraphOp.SOFTMAX:
            producer = next(item for item in self.spec.nodes if item.name == node.inputs[0])
            allowed = _edge_mask(batch, cast(str, producer.attr("mode")))
            probabilities = torch.softmax(values[node.inputs[0]], dim=-1)
            probabilities = probabilities.masked_fill(~allowed, 0.0)
            denominator = probabilities.sum(dim=-1, keepdim=True).clamp_min(
                torch.finfo(probabilities.dtype).tiny
            )
            return probabilities / denominator
        if node.op is GraphOp.AGGREGATE:
            edges = values[node.inputs[0]]
            tokens = values[node.inputs[1]]
            heads = edges.shape[1]
            value = _split_heads(tokens, heads)
            attended = torch.matmul(edges, value)
            return attended.transpose(1, 2).reshape(tokens.shape)
        if node.op is GraphOp.POOL:
            tokens = values[node.inputs[0]]
            weights = batch.valid.unsqueeze(-1).to(tokens)
            return (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        if node.op is GraphOp.BROADCAST:
            state = values[node.inputs[0]]
            return state.unsqueeze(1).expand(-1, batch.token_count, -1)
        if node.op is GraphOp.SCAN:
            if self.cell is None:
                raise RuntimeError("validated SCAN lost its cell")
            tokens = values[node.inputs[0]]
            state = torch.zeros(
                tokens.shape[0], tokens.shape[2], dtype=tokens.dtype, device=tokens.device
            )
            outputs: list[Tensor] = []
            for index in range(tokens.shape[1]):
                proposal = self.cell(tokens[:, index], state)
                valid = batch.valid[:, index : index + 1]
                state = torch.where(valid, proposal, state)
                outputs.append(state)
            return torch.stack(outputs, dim=1)
        raise AssertionError(node.op)


def _split_heads(tokens: Tensor, heads: int) -> Tensor:
    dimension = tokens.shape[-1] // heads
    return tokens.reshape(tokens.shape[0], tokens.shape[1], heads, dimension).transpose(1, 2)


def _edge_mask(batch: PrimitiveBatch, mode: str) -> Tensor:
    allowed = batch.valid[:, None, :, None] & batch.valid[:, None, None, :]
    if mode == "CAUSAL":
        causal = torch.ones(
            batch.token_count,
            batch.token_count,
            dtype=torch.bool,
            device=batch.values.device,
        ).tril()
        allowed = allowed & causal[None, None]
    return allowed


def _shift(tokens: Tensor, layout: PrimitiveLayout, node: GraphNode) -> Tensor:
    result = torch.zeros_like(tokens)
    if layout is PrimitiveLayout.SEQUENCE:
        dt = cast(int, node.attr("dt", 0))
        if dt == 0:
            return tokens
        amount = -dt
        result[:, amount:] = tokens[:, :-amount]
        return result
    if layout is PrimitiveLayout.GRID:
        dx = cast(int, node.attr("dx", 0))
        dy = cast(int, node.attr("dy", 0))
        grid = tokens.reshape(tokens.shape[0], 2, 4, tokens.shape[-1])
        output = torch.zeros_like(grid)
        source_y = slice(max(0, -dy), min(2, 2 - dy))
        target_y = slice(max(0, dy), min(2, 2 + dy))
        source_x = slice(max(0, -dx), min(4, 4 - dx))
        target_x = slice(max(0, dx), min(4, 4 + dx))
        output[:, target_y, target_x] = grid[:, source_y, source_x]
        return output.reshape_as(tokens)
    return tokens

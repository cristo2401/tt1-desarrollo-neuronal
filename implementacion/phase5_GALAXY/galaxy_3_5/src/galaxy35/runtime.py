"""Two parallel slots with independent state and strictly neutral insertion."""

from __future__ import annotations

import copy
from contextlib import contextmanager

import torch
from galaxy2_r14.core import ActiveStatic, CarrierModel, verified_from
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from torch import nn

from .common import SCHEMA, capture_rng, restore_rng


class PairCarrier(nn.Module):
    def __init__(self, seed, insertion, *, layout, width=16):
        super().__init__()
        if insertion not in ("PRE_BODY", "POST_BODY") or width != 16:
            raise ValueError("unsupported paired receiver")
        if layout not in ("SET", "SEQUENCE", "GRID"):
            raise ValueError("unknown layout")
        self.head = CarrierModel(seed, width, insertion).head
        self.gates = nn.ParameterDict(
            {key: nn.Parameter(torch.zeros(())) for key in ("P", "Q")}
        )
        self.slots = nn.ModuleDict()
        self.specs = {}
        self.layout, self.insertion, self.width, self.seed = (
            layout,
            insertion,
            width,
            seed,
        )

    def install(self, slot, row=None, *, seed, static_count=None):
        if slot not in ("P", "Q") or slot in self.slots:
            raise ValueError("slot missing or already occupied")
        if (row is None) == (static_count is None):
            raise ValueError("exactly one program or static block required")
        if row is not None:
            if row["genome"]["layout"] != self.layout:
                raise ValueError("layout mismatch")
            block = BatchedCheckInterpreter(
                verified_from(row), initialization_seed=seed
            )
            spec = {"kind": "program", "program": copy.deepcopy(row), "seed": seed}
        else:
            if type(static_count) is not int or static_count < 0:
                raise ValueError("invalid static size")
            block = ActiveStatic(static_count, seed)
            spec = {"kind": "static", "count": static_count, "seed": seed}
        device = next(self.head.parameters()).device
        self.slots[slot] = block.to(device)
        self.specs[slot] = spec
        return self

    def freeze_slot(self, slot):
        if slot not in self.slots:
            raise ValueError("cannot freeze absent slot")
        self.slots[slot].requires_grad_(False)
        self.gates[slot].requires_grad_(False)

    def description(self):
        return {
            "schema": SCHEMA,
            "layout": self.layout,
            "width": self.width,
            "insertion": self.insertion,
            "seed": self.seed,
            "specs": copy.deepcopy(self.specs),
            "trainable": {n: p.requires_grad for n, p in self.named_parameters()},
            "composition": "parallel_same_input_separate_state",
        }

    @classmethod
    def from_description(cls, description):
        if (
            description["schema"] != SCHEMA
            or description["composition"] != "parallel_same_input_separate_state"
        ):
            raise ValueError("unsupported topology")
        model = cls(
            description["seed"],
            description["insertion"],
            layout=description["layout"],
            width=description["width"],
        )
        for name in ("P", "Q"):
            if name not in description["specs"]:
                continue
            spec = description["specs"][name]
            model.install(
                name,
                spec.get("program"),
                seed=spec["seed"],
                static_count=spec.get("count"),
            )
        if set(description["trainable"]) != set(dict(model.named_parameters())):
            raise ValueError("trainability schema mismatch")
        for name, p in model.named_parameters():
            p.requires_grad_(description["trainable"][name])
        return model

    def forward(self, tokens, state=None):
        incoming = {} if state is None else state
        valid = {
            f"{slot}/{item.name}"
            for slot in self.slots
            if self.specs[slot]["kind"] == "program"
            for item in self.slots[slot].verified.physical_program.states
        }
        if set(incoming) - valid:
            raise ValueError("unknown state namespace")
        x = (
            tokens
            if self.insertion == "PRE_BODY"
            else tokens + self.head["body"](tokens)
        )
        out, next_state, writes = x, dict(incoming), 0
        for slot in ("P", "Q"):
            if slot not in self.slots:
                continue
            block = self.slots[slot]
            if self.specs[slot]["kind"] == "program":
                local = {
                    k.split("/", 1)[1]: v
                    for k, v in incoming.items()
                    if k.startswith(slot + "/")
                }
                result = block(x, local)
                value = result.output
                # Closed gates still get a gradient from the internal output. State commits
                # are disabled, so neutral insertion cannot warm up hidden external state.
                if bool(self.gates[slot].detach() != 0):
                    next_state.update(
                        {slot + "/" + k: v for k, v in result.next_state.items()}
                    )
                    writes += result.state_writes
            else:
                value = block(x)
            out = out + self.gates[slot].tanh() * (value - x)
        if self.insertion == "PRE_BODY":
            out = out + self.head["body"](out)
        logits = self.head["readout"](out.mean(1))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite paired receiver output")
        return logits, next_state, writes


@contextmanager
def transaction(model, optimizer=None):
    """In-memory exact rollback, including structural mutation and exceptional exits."""
    saved = copy.deepcopy(model.__dict__)
    grads = {
        n: None if p.grad is None else p.grad.detach().clone()
        for n, p in model.named_parameters()
    }
    opt_state = None if optimizer is None else copy.deepcopy(optimizer.state_dict())
    rng = capture_rng()
    try:
        yield model
    finally:
        model.__dict__.clear()
        model.__dict__.update(saved)
        for name, parameter in model.named_parameters():
            parameter.grad = grads[name]
        if optimizer is not None:
            # Rebind parameters after restoring the module tree.
            expected = [p for p in model.parameters() if p.requires_grad]
            if len(optimizer.param_groups) != 1:
                raise ValueError("transaction supports one declared optimizer group")
            optimizer.param_groups[0]["params"] = expected
            optimizer.load_state_dict(opt_state)
        restore_rng(rng)


@torch.inference_mode()
def assert_neutral(parent, candidate, tokens, state=None):
    a = parent(tokens, state)
    b = candidate(tokens, state)
    if not torch.equal(a[0], b[0]) or a[2] != b[2] or a[1].keys() != b[1].keys():
        raise AssertionError("nonneutral insertion")
    if any(not torch.equal(a[1][k], b[1][k]) for k in a[1]):
        raise AssertionError("insertion modified existing state")

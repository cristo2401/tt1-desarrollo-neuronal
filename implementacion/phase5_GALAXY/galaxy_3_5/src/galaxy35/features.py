"""Predecision probes only: no adaptation, future damage or evaluation labels."""

from __future__ import annotations

import copy
import time

import torch
from galaxy2_r14.core import verified_from
from galaxy3r3.service import validate_support
from neurodev_galaxy2.runtime_fast import BatchedCheckInterpreter
from neurodev_galaxy2.twins import module_sha256

from .catalog import piece_seed
from .common import capture_rng, restore_rng
from .graph import signed_log
from .runtime import PairCarrier
from .training import measure


class SupportPanel:
    def __init__(self, source, device):
        self.mechanism = source.mechanism
        self.values = tuple(
            x[:64].to(device) for x in source.device_tensors(torch.device("cpu"))
        )

    def __len__(self):
        return len(self.values[1])

    def device_tensors(self, device):
        return tuple(x.to(device) for x in self.values)


def validate_receiver(model, q):
    if (
        type(model) is not PairCarrier
        or model.width != 16
        or model.layout != q["layout"]
        or model.insertion != q["insertion"]
    ):
        raise ValueError("receiver description mismatch")
    if any(
        p.dtype != torch.float32 or not torch.isfinite(p).all()
        for p in model.parameters()
    ):
        raise ValueError("nonfinite or nonfloat32 receiver")
    if q["regime"] == "F" and model.slots:
        raise ValueError("F must start without installed programs")
    if q["regime"] != "F" and set(model.slots) != {"P"}:
        raise ValueError("E requires established P only")


@torch.inference_mode()
def compute(q, p, candidates, parent, support):
    validate_receiver(parent, q)
    validate_support(support, q["layout"])
    before = module_sha256(parent)
    rng = capture_rng()
    started = time.perf_counter()
    try:
        host = copy.deepcopy(parent).cpu()
        blocks = {}
        for row in [p, *candidates]:
            if row is p and "P" in host.slots:
                block = host.slots["P"]
            else:
                block = BatchedCheckInterpreter(
                    verified_from(row), initialization_seed=piece_seed(q, row)
                )
            blocks[row["program_sha256"]] = block
        context = [
            float(q["insertion"] == "POST_BODY"),
            float(q["regime"] != "F"),
            float(q["regime"] == "E_FROZEN"),
            float(host.gates["P"].tanh()),
        ]
        summaries = {r["program_sha256"]: [] for r in [p, *candidates]}
        relations = {r["program_sha256"]: [] for r in candidates}
        for role in ("a_qual", "b_train"):
            panel = SupportPanel(support[role], "cpu")
            measured = measure(host, panel, torch.device("cpu"))
            x, _, _ = panel.device_tensors(torch.device("cpu"))
            context += [
                measured["accuracy"],
                measured["loss"],
                float(panel.mechanism.episodic),
            ]
            if q["insertion"] == "POST_BODY":
                x = x + host.head["body"](x)
            context += [
                signed_log(x.mean()),
                signed_log(x.std()),
                signed_log(x.square().mean()),
            ]
            responses = {}
            for row in [p, *candidates]:
                block = blocks[row["program_sha256"]]
                if panel.mechanism.episodic:
                    paired = x.reshape(-1, 2, 8, 48)
                    first = block(paired[:, 0], {})
                    second = block(paired[:, 1], first.next_state)
                    reset = block(paired[:, 1], {})
                    value, original = second.output, paired[:, 1]
                    state_effect = (second.output - reset.output).square().mean().sqrt()
                else:
                    first = block(x, {})
                    value, original = first.output, x
                    state_effect = x.new_zeros(())
                delta = value - original
                responses[row["program_sha256"]] = delta.flatten()
                summaries[row["program_sha256"]] += [
                    signed_log(z)
                    for z in (
                        delta.mean(),
                        delta.square().mean().sqrt(),
                        value.std(),
                        state_effect,
                        (delta * original).mean(),
                        delta.abs().max(),
                    )
                ]
            dp = responses[p["program_sha256"]]
            for row in candidates:
                dq = responses[row["program_sha256"]]
                relations[row["program_sha256"]] += [
                    float(
                        torch.nn.functional.cosine_similarity(dp, dq, dim=0, eps=1e-8)
                    ),
                    signed_log((dp * dq).mean()),
                    signed_log((dp - dq).square().mean().sqrt()),
                ]
        return {
            "context": context,
            "P": summaries[p["program_sha256"]],
            "candidates": [
                {
                    "hash": r["program_sha256"],
                    "Q": summaries[r["program_sha256"]],
                    "relation": relations[r["program_sha256"]],
                }
                for r in candidates
            ],
            "support_roles": ["a_qual", "b_train"],
            "support_hashes": {k: v.sha256 for k, v in support.items()},
            "parent_hash": before,
            "seconds": time.perf_counter() - started,
            "optimizer_steps": 0,
            "outer_panels_used": False,
        }
    finally:
        restore_rng(rng)
        if module_sha256(parent) != before:
            raise AssertionError("query mutated receptor")

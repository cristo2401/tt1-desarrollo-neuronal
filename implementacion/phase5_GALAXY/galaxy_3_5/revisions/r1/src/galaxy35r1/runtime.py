"""Explicit private episode state; output/public neutrality does not mean no internal work."""

from __future__ import annotations

import copy

import torch
from galaxy35.common import SCHEMA as OLD_SCHEMA
from galaxy35.runtime import PairCarrier
from neurodev_galaxy2.durability import load_checkpoint

from .common import SCHEMA


def empty_state():
    return {"public": {}, "private": {}}


def state_bytes(state):
    return {
        channel: sum(v.numel() * v.element_size() for v in state[channel].values())
        for channel in ("public", "private")
    }


class BootstrapCarrier(PairCarrier):
    def __init__(self, seed, insertion, *, layout, width=16, policy="private"):
        super().__init__(seed, insertion, layout=layout, width=width)
        if policy not in ("private", "strict"):
            raise ValueError("unknown bootstrap policy")
        self.policy = policy

    def description(self):
        return {
            **super().description(),
            "schema": SCHEMA,
            "bootstrap_policy": self.policy,
            "private_state": "explicit_episode_local_no_hidden_module_cache",
        }

    @classmethod
    def from_description(cls, description):
        if (
            description.get("schema") != SCHEMA
            or description.get("private_state")
            != "explicit_episode_local_no_hidden_module_cache"
        ):
            raise ValueError("unknown state contract")
        if description.get("bootstrap_policy") not in ("strict", "private"):
            raise ValueError("unknown bootstrap policy")
        old = {**description, "schema": OLD_SCHEMA}
        result = super().from_description(old)
        result.policy = description["bootstrap_policy"]
        return result

    def validate_state(self, state):
        if state is None or state == {}:
            state = empty_state()
        if (
            type(state) is not dict
            or set(state) != {"public", "private"}
            or any(type(v) is not dict for v in state.values())
        ):
            raise ValueError("explicit public/private state required")
        valid = {
            f"{slot}/{s.name}"
            for slot in self.slots
            if self.specs[slot]["kind"] == "program"
            for s in self.slots[slot].verified.physical_program.states
        }
        for channel in state:
            if set(state[channel]) - valid:
                raise ValueError("foreign state namespace")
            if any(
                not isinstance(t, torch.Tensor)
                or t.dtype != torch.float32
                or not torch.isfinite(t).all()
                for t in state[channel].values()
            ):
                raise ValueError("nonfinite or invalid state")
        if self.policy == "strict" and state["private"]:
            raise ValueError("strict carrier cannot consume private state")
        return state

    def forward(self, tokens, state=None):
        state = self.validate_state(state)
        public, private = dict(state["public"]), dict(state["private"])
        x = (
            tokens
            if self.insertion == "PRE_BODY"
            else tokens + self.head["body"](tokens)
        )
        out, writes = x, 0
        for slot in ("P", "Q"):
            if slot not in self.slots:
                continue
            prefix = slot + "/"
            opened = bool(self.gates[slot].detach() != 0)
            if self.specs[slot]["kind"] == "program":
                pub = {
                    k[len(prefix) :]: v
                    for k, v in state["public"].items()
                    if k.startswith(prefix)
                }
                pri = {
                    k[len(prefix) :]: v
                    for k, v in state["private"].items()
                    if k.startswith(prefix)
                }
                local = (
                    (pub or pri)
                    if opened
                    else (pri or pub)
                    if self.policy == "private"
                    else pub
                )
                result = self.slots[slot](x, local)
                value = result.output
                if opened:
                    public.update({prefix + k: v for k, v in result.next_state.items()})
                    private = {
                        k: v for k, v in private.items() if not k.startswith(prefix)
                    }
                    writes += result.state_writes
                elif self.policy == "private":
                    private.update(
                        {prefix + k: v for k, v in result.next_state.items()}
                    )
                    writes += result.state_writes
            else:
                value = self.slots[slot](x)
            out = out + self.gates[slot].tanh() * (value - x)
        if self.insertion == "PRE_BODY":
            out = out + self.head["body"](out)
        logits = self.head["readout"](out.mean(1))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite paired output")
        return logits, {"public": public, "private": private}, writes


@torch.inference_mode()
def assert_neutral_episode(parent, candidate, calls):
    """Exact logits and existing public state; private state changes are declared and metered."""
    a_state, b_state, peak, writes = empty_state(), empty_state(), 0, 0
    for x in calls:
        a, a_state, _ = parent(x, a_state)
        b, b_state, count = candidate(x, b_state)
        if (
            not torch.equal(a, b)
            or a_state["public"].keys() != b_state["public"].keys()
        ):
            raise AssertionError("output/public insertion is not neutral")
        if any(
            not torch.equal(v, b_state["public"][k])
            for k, v in a_state["public"].items()
        ):
            raise AssertionError("existing public state changed")
        peak, writes = max(peak, state_bytes(b_state)["private"]), writes + count
    return {
        "public_and_output_neutral": True,
        "total_internal_writes": writes,
        "private_peak_bytes": peak,
        "internal_state_identical": not bool(peak),
    }


def restore_model(path, device="cpu"):
    saved = load_checkpoint(path, device=torch.device(device))
    model = BootstrapCarrier.from_description(saved["description"]).to(device)
    model.load_state_dict(saved["model"])
    return model, saved


def legacy_clone(parent):
    description = copy.deepcopy(parent.description())
    description["schema"] = OLD_SCHEMA
    clone = PairCarrier.from_description(description)
    clone.load_state_dict(parent.state_dict())
    return clone

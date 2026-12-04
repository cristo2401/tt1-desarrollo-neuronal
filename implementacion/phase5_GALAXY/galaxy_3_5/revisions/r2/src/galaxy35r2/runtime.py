from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import replace

import torch
from galaxy35r1.runtime import BootstrapCarrier, assert_neutral_episode, empty_state
from neurodev_galaxy2.durability import load_checkpoint

from .common import SCHEMA

__all__ = [
    "EstablishedCarrier",
    "assert_neutral_episode",
    "empty_state",
    "mask_contribution",
    "restore_model",
    "use_probe",
]


class EstablishedCarrier(BootstrapCarrier):
    def description(self):
        return {
            **super().description(),
            "schema": SCHEMA,
            "experiment": "E_established_P",
        }

    @classmethod
    def from_description(cls, d):
        if d.get("schema") != SCHEMA or d.get("experiment") != "E_established_P":
            raise ValueError("unsupported E state contract")
        model = cls(
            d["seed"],
            d["insertion"],
            layout=d["layout"],
            width=d["width"],
            policy=d["bootstrap_policy"],
        )
        for slot in ("P", "Q"):
            if slot in d["specs"]:
                spec = d["specs"][slot]
                model.install(
                    slot,
                    spec.get("program"),
                    seed=spec["seed"],
                    static_count=spec.get("count"),
                )
        if set(d["trainable"]) != set(dict(model.named_parameters())):
            raise ValueError("trainability schema mismatch")
        for name, p in model.named_parameters():
            p.requires_grad_(d["trainable"][name])
        return model


@contextmanager
def mask_contribution(model, slot):
    """Keep the real gate and state commit; replace output with the branch input."""
    if slot not in model.slots or model.specs[slot]["kind"] != "program":
        raise ValueError("program slot required")

    def hook(_module, args, result):
        return replace(result, output=args[0])

    handle = model.slots[slot].register_forward_hook(hook)
    try:
        yield model
    finally:
        handle.remove()


def restore_model(path, device="cpu"):
    saved = load_checkpoint(path, device=torch.device(device))
    model = EstablishedCarrier.from_description(saved["description"]).to(device)
    model.load_state_dict(saved["model"])
    return model, saved


@torch.inference_mode()
def use_probe(parent, panel):
    host = copy.deepcopy(parent)
    device = next(host.parameters()).device
    x, y, _ = panel.device_tensors(device)
    x, y = x[:64], y[:64]
    rows = []
    for start in (0, 32):
        a, state_a, _ = host(x[start : start + 32], {})
        with mask_contribution(host, "P"):
            b, state_b, _ = host(x[start : start + 32], {})
        same = all(
            state_a[c].keys() == state_b[c].keys()
            and all(torch.equal(v, state_b[c][k]) for k, v in state_a[c].items())
            for c in ("public", "private")
        )
        if not same:
            raise AssertionError("output intervention changed P state")
        nrms = float(
            (a - b).square().mean().sqrt() / a.square().mean().sqrt().clamp_min(1e-6)
        )
        rows.append(
            {
                "normalized_rms": nrms,
                "state_identical": same,
                "natural_accuracy": float(
                    (a.argmax(-1) == y[start : start + 32]).float().mean()
                ),
                "masked_accuracy": float(
                    (b.argmax(-1) == y[start : start + 32]).float().mean()
                ),
                "loss_increase": float(
                    torch.nn.functional.cross_entropy(b, y[start : start + 32])
                    - torch.nn.functional.cross_entropy(a, y[start : start + 32])
                ),
            }
        )
    return {
        "used": all(r["normalized_rms"] >= 1e-4 for r in rows),
        "halves": rows,
        "gate_tanh": float(host.gates["P"].tanh()),
        "episodic": False,
        "scope": "non_episodic_A_qualification_only",
    }

"""Error-aligned predecision probes on clones; no updates and no exterior panels."""

from __future__ import annotations

import copy
import time

import torch
from galaxy35.catalog import piece_seed
from galaxy35.common import capture_rng, restore_rng
from galaxy35.features import SupportPanel
from galaxy35.features import compute as baseline_compute
from galaxy35.graph import signed_log
from neurodev_galaxy2.twins import module_sha256
from torch.nn import functional as F

from .runtime import legacy_clone


def gate_gradient(model, x, y, *, episodic):
    if episodic:
        x, y = x.reshape(-1, 2, 8, 48), y.reshape(-1, 2)
        a, state, _ = model(x[:, 0], {})
        b, _, _ = model(x[:, 1], state)
        loss = (F.cross_entropy(a, y[:, 0]) + F.cross_entropy(b, y[:, 1])) / 2
    else:
        logits, _, _ = model(x, {})
        loss = F.cross_entropy(logits, y)
    gradients = torch.autograd.grad(
        loss, (model.gates["P"], model.gates["Q"]), allow_unused=False
    )
    return [float(g.detach()) for g in gradients]


def compute(q, p, candidates, parent, support):
    before, rng = module_sha256(parent), capture_rng()
    started = time.perf_counter()
    try:
        base = baseline_compute(q, p, candidates, legacy_clone(parent).cpu(), support)
        enhancements = []
        for candidate in candidates:
            model = copy.deepcopy(parent).cpu()
            model.install("P", p, seed=piece_seed(q, p)).install(
                "Q", candidate, seed=piece_seed(q, candidate)
            )
            values = []
            for role in ("a_qual", "b_train"):
                panel = SupportPanel(support[role], "cpu")
                x, y, _ = panel.device_tensors(torch.device("cpu"))
                gradients = torch.tensor(
                    [
                        gate_gradient(
                            model,
                            x[start : start + 32],
                            y[start : start + 32],
                            episodic=panel.mechanism.episodic,
                        )
                        for start in (0, 32)
                    ]
                )
                for index in range(2):
                    values += [
                        signed_log(gradients[:, index].mean()),
                        signed_log(gradients[:, index].abs().mean()),
                        signed_log(gradients[:, index].std(unbiased=False)),
                    ]
                values += [
                    signed_log((gradients[:, 0] * gradients[:, 1]).mean()),
                    float(torch.sign(gradients[0, 1]) == torch.sign(gradients[1, 1])),
                ]
            for piece in (p, candidate):
                probe = piece["temporal_probe"]
                values += [
                    float(probe["cold_identity"]),
                    float(probe["temporal_transport"]),
                    signed_log(
                        sum(r["natural_reset_rms"] for r in probe["measurements"]) / 2
                    ),
                ]
            enhancements.append(values)
        base["context"] += [float(q["policy"] == "private")]
        for i, row in enumerate(base["candidates"]):
            row["gradient_probe"] = enhancements[i]
        base.update(
            {
                "seconds_including_gradient_probes": time.perf_counter() - started,
                "gradient_backward_calls": len(candidates) * 4,
                "optimizer_steps": 0,
                "outer_panels_used": False,
                "support_call_limit_per_role": 64,
            }
        )
        return base
    finally:
        restore_rng(rng)
        if module_sha256(parent) != before:
            raise AssertionError("gradient probe changed receiver")

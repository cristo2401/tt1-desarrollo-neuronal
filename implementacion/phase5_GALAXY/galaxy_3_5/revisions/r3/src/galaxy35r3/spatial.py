"""Read-only predecision observations on true GRID positions, not instruction order."""
from __future__ import annotations

import copy
import time
import numpy as np
import torch
from torch.nn import functional as F
from galaxy35.common import capture_rng, restore_rng
from galaxy35r2.catalog import key
from galaxy35r2.common import initialize_worker
from galaxy35r2.experiment import parent_for, make_arm, data_for
from galaxy35r2.features import calls
from galaxy3r3.service import validate_support
from neurodev_galaxy2.durability import load_json, worker_lock
from neurodev_galaxy2.twins import module_sha256
from .common import ART, put


def cosine(a, b):
    return (a * b).sum(-1) / (a.square().sum(-1).sqrt() * b.square().sum(-1).sqrt()).clamp_min(1e-12)


def maps_for(x, p, q, gradient):
    """[batch,8,48] -> [12,2,4]; feature channels are not treated as space."""
    if any(v.ndim != 3 or v.shape[1:] != (8, 48) for v in (x, p, q, gradient)):
        raise ValueError("wrong physical GRID shape")
    rms = lambda v: v.square().mean(-1).sqrt()
    columns = [x.mean(-1), rms(x), p.mean(-1), rms(p), q.mean(-1), rms(q),
               cosine(p, q), cosine(q, x), rms(gradient),
               (gradient * p).sum(-1), (gradient * q).sum(-1), cosine(gradient, q)]
    transformed = [v if i in (6, 7, 11) else v.sign() * torch.log1p(v.abs()) for i, v in enumerate(columns)]
    result = torch.stack(transformed, 1).mean(0).reshape(12, 2, 4)
    if not torch.isfinite(result).all():
        raise FloatingPointError("nonfinite spatial observation")
    return result


def compute(q, p_program, candidates, parent, support):
    if q["layout"] != "GRID" or parent.layout != "GRID":
        raise ValueError("spatial study is GRID only")
    if set(support) != {"a_qual", "b_train"}:
        raise ValueError("only predecision support is permitted")
    validate_support(support, "GRID")
    if len(candidates) != 4 or parent.insertion != q["insertion"]:
        raise ValueError("wrong candidate count or insertion")
    if parent.specs["P"]["program"] != p_program or set(parent.slots) != {"P"}:
        raise ValueError("established P required")
    before, rng, start = module_sha256(parent), capture_rng(), time.perf_counter()
    grads = {n: None if p.grad is None else p.grad.clone() for n, p in parent.named_parameters()}
    meter = {"organism_example_calls": 0, "piece_example_calls": 0, "backwards": 0,
             "weight_updates": 0, "unique_examples_per_role": 64}
    try:
        host = copy.deepcopy(parent).cpu().eval()
        observations, mask = [], []
        for role in ("a_qual", "b_train"):
            panel = support[role]
            x, y, _ = panel.device_tensors(torch.device("cpu"))
            x, y = x[:64], y[:64]
            state = {}
            recorded = []
            for xx, yy in calls(x, y, panel.mechanism.episodic):
                captured = {}
                def hook(_module, args, result):
                    captured.update(x=args[0], p=result.output - args[0])
                handle = host.slots["P"].register_forward_hook(hook)
                try:
                    logits, state, _ = host(xx.detach().requires_grad_(True), state)
                    gradient = torch.autograd.grad(F.cross_entropy(logits, yy, reduction="sum"), captured["x"], retain_graph=True)[0]
                    recorded.append(tuple(v.detach() for v in (captured["x"], captured["p"], gradient)))
                    # No backpropagation through earlier calls is required by this local probe.
                    state = {channel: {k: v.detach() for k, v in values.items()} for channel, values in state.items()}
                finally:
                    handle.remove()
                meter["organism_example_calls"] += len(xx)
                meter["backwards"] += 1
            observations.append(recorded)
            mask.extend([1] * len(recorded) + [0] * (2 - len(recorded)))
        maps = []
        for candidate in candidates:
            clone = make_arm(parent, q, {"row": candidate}).cpu().eval()
            piece = clone.slots["Q"]
            channels = []
            with torch.no_grad():
                for recorded in observations:
                    incoming = {}
                    for x, dp, gradient in recorded:
                        result = piece(x, incoming)
                        incoming = result.next_state
                        channels.append(maps_for(x, dp, result.output - x, gradient))
                        meter["piece_example_calls"] += len(x)
                    if len(recorded) == 1:
                        channels.append(torch.zeros(12, 2, 4))
            maps.append(torch.cat(channels))
        if meter["organism_example_calls"] > 256 or meter["piece_example_calls"] > 1024 or meter["backwards"] > 4:
            raise RuntimeError("spatial probe budget exceeded")
        unchanged_grads = all((p.grad is None if grads[n] is None else p.grad is not None and torch.equal(p.grad, grads[n])) for n, p in parent.named_parameters())
        if module_sha256(parent) != before or not unchanged_grads:
            raise AssertionError("probe mutated parent")
        return {"query": q, "maps": torch.stack(maps).tolist(), "moment_mask": mask,
                "meter": meter, "parent_unchanged": True, "seconds": time.perf_counter() - start}
    finally:
        restore_rng(rng)


def job(payload):
    q, p, candidates = payload
    initialize_worker("cpu")
    path = ART / "spatial" / (key(q) + ".json")
    with worker_lock(path.with_suffix(".lock")):
        if path.exists():
            return {"path": str(path), "cached": True}
        parent = parent_for(q)
        all_panels = data_for(q)
        value = compute(q, p, candidates, parent, {k: all_panels[k] for k in ("a_qual", "b_train")})
        put(path, value)
        return {"path": str(path), "seconds": value["seconds"]}

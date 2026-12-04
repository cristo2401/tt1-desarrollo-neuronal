"""Bounded structural/functional observation of an established receiver, never a fit."""

from __future__ import annotations

import copy
import time
from dataclasses import asdict

import torch
from galaxy3r3.service import validate_support
from galaxy35.common import capture_rng, restore_rng
from galaxy35.graph import signed_log
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.twins import module_sha256
from torch.nn import functional as F

from .catalog import key, queries
from .common import ART, initialize_worker, put, verify_freeze
from .contracts import FEATURE_VERSION, ProbeMeter, validate_features
from .experiment import data_for, make_arm, parent_for


def stats(value):
    v = value.detach().float()
    return [
        signed_log(z)
        for z in (
            v.mean(),
            v.square().mean().sqrt(),
            v.std(unbiased=False),
            v.abs().max(),
        )
    ]


def calls(x, y, episodic):
    if episodic:
        x, y = x.reshape(-1, 2, 8, 48), y.reshape(-1, 2)
        return [(x[:, i], y[:, i]) for i in (0, 1)]
    return [(x, y)]


@torch.no_grad()
def observe_receiver(host, panel, role, meter):
    x, y, _ = panel.device_tensors(torch.device("cpu"))
    x, y = x[:64], y[:64]
    episode = panel.mechanism.episodic
    state, local, receiver = {}, [], []

    def hook(_module, args):
        local.append(args[0].detach().clone())

    handle = host.slots["P"].register_forward_pre_hook(hook)
    try:
        for moment, (xx, yy) in enumerate(calls(x, y, episode)):
            z, state, writes = host(xx, state)
            meter.organism_example_calls += len(xx)
            receiver.append(
                [
                    float(role),
                    float(moment),
                    float(episode),
                    float(host.insertion == "POST_BODY"),
                    float(host.gates["P"].requires_grad),
                    float(host.gates["P"].tanh()),
                    float((z.argmax(-1) == yy).float().mean()),
                    signed_log(F.cross_entropy(z, yy)),
                    *stats(local[-1]),
                    *stats(z),
                    signed_log(writes / len(xx)),
                    signed_log(
                        sum(
                            t.numel()
                            for channel in state.values()
                            for t in channel.values()
                        )
                        / len(xx)
                    ),
                ]
            )
    finally:
        handle.remove()
    if not episode:
        receiver.append([0.0] * len(receiver[0]))
    return local, receiver, [1, int(episode)], (x, y, episode)


@torch.no_grad()
def observe_piece(piece, local, role, slot, meter):
    temporal = len(local) == 2
    first = piece(local[0], {})
    meter.piece_example_calls += len(local[0])
    results = [(first, local[0], 0)]
    if temporal:
        state = first.next_state
        generator = torch.Generator().manual_seed(352016 + role)
        permutation = torch.randperm(len(local[1]), generator=generator)
        for condition, incoming in enumerate(
            (state, {}, {k: v[permutation] for k, v in state.items()}), 1
        ):
            result = piece(local[1], incoming)
            meter.piece_example_calls += len(local[1])
            results.append((result, local[1], condition))
    tokens = []
    for result, x, condition in results:
        delta = result.output - x
        tokens.append(
            [
                float(slot),
                float(role),
                float(condition),
                float(temporal),
                *stats(delta),
                *stats(result.output),
                signed_log((delta * x).mean()),
                signed_log(result.state_writes / len(x)),
                signed_log(sum(v.numel() for v in result.next_state.values()) / len(x)),
            ]
        )
    mask = [1] * len(tokens) + [0] * (4 - len(tokens))
    tokens += [[0.0] * len(tokens[0]) for _ in range(4 - len(tokens))]
    halves = []
    for half in (0, 1):
        summaries = []
        for result, x, condition in results:
            if condition > 1:
                continue
            begin, end = half * (len(x) // 2), (half + 1) * (len(x) // 2)
            summaries.append(
                stats((result.output - x)[begin:end]) + stats(result.output[begin:end])
            )
        halves.append(torch.tensor(summaries).mean(0).tolist())
    return tokens, mask, halves


def gradient_probe(host, observations, meter):
    gradients = []
    for x, y, episode in observations:
        rows = []
        available = [host.gates[k].requires_grad for k in ("P", "Q")]
        parameters = [host.gates[k] for k, ok in zip(("P", "Q"), available) if ok]
        for start in (0, 32):
            losses, state = [], {}
            for xx, yy in calls(x[start : start + 32], y[start : start + 32], episode):
                z, state, _ = host(xx, state)
                losses.append(F.cross_entropy(z, yy))
                meter.organism_example_calls += len(xx)
            raw = iter(torch.autograd.grad(torch.stack(losses).mean(), parameters))
            rows.append([float(next(raw).detach()) if ok else None for ok in available])
            meter.backwards += 1
        for i, ok in enumerate(available):
            values = torch.tensor([r[i] for r in rows]) if ok else torch.zeros(2)
            gradients += [
                float(ok),
                signed_log(values.mean()),
                signed_log(values.abs().mean()),
                signed_log(values.std(unbiased=False)),
            ]
    return gradients


def compute(q, p, candidates, parent, support):
    validate_support(support, q["layout"])
    if (
        set(parent.slots) != {"P"}
        or parent.specs["P"].get("program") != p
        or parent.layout != q["layout"]
        or parent.insertion != q["insertion"]
    ):
        raise ValueError("E requires the original established P and matching receiver")
    if len(candidates) != 4:
        raise ValueError("registered four-candidate pool required")
    before, rng, started = module_sha256(parent), capture_rng(), time.perf_counter()
    meter = ProbeMeter()
    try:
        host = copy.deepcopy(parent).cpu().eval()
        local, receivers, masks, observations, p_tokens, p_masks = (
            [],
            [],
            [],
            [],
            [],
            [],
        )
        p_aux = []
        for role, name in enumerate(("a_qual", "b_train")):
            loc, rec, mask, observation = observe_receiver(
                host, support[name], role, meter
            )
            ts, ms, aux = observe_piece(host.slots["P"], loc, role, 0, meter)
            p_aux.append(aux)
            local.append(loc)
            receivers += rec
            masks += mask
            observations.append(observation)
            p_tokens += ts
            p_masks += ms
        rows = []
        for candidate in candidates:
            model = make_arm(host, q, {"row": candidate})
            q_tokens, q_masks, q_aux = [], [], []
            for role, loc in enumerate(local):
                ts, ms, aux = observe_piece(model.slots["Q"], loc, role, 1, meter)
                q_aux.append(aux)
                q_tokens += ts
                q_masks += ms
            rows.append(
                {
                    "functional": p_tokens + q_tokens,
                    "functional_mask": p_masks + q_masks,
                    "receiver": receivers,
                    "receiver_mask": masks,
                    "gradients": gradient_probe(model, observations, meter),
                    "auxiliary_train": [
                        torch.tensor(v).mean(0)[0].tolist() for v in (p_aux, q_aux)
                    ],
                    "auxiliary_check": [
                        torch.tensor(v).mean(0)[1].tolist() for v in (p_aux, q_aux)
                    ],
                }
            )
        result = {
            "version": FEATURE_VERSION,
            "candidates": rows,
            "meter": asdict(meter),
            "optimizer_steps": 0,
            "outer_panels_used": False,
            "parent_hash": before,
            "parent_description": canonical_sha256(parent.description()),
            "support_hashes": {k: v.sha256 for k, v in support.items()},
            "program_hashes": [r["program_sha256"] for r in [p, *candidates]],
            "seconds": time.perf_counter() - started,
        }
        validate_features(result)
        return result
    finally:
        restore_rng(rng)
        if module_sha256(parent) != before:
            raise AssertionError("probe mutated the parent")


def run(catalog, *, args, deadline, stopped):
    initialize_worker("cpu")
    freeze = verify_freeze()
    from neurodev_galaxy2.provenance import file_sha256

    from .common import ROOT

    sources = {
        str(ROOT / "src/galaxy35r2" / (n + ".py")): file_sha256(
            ROOT / "src/galaxy35r2" / (n + ".py")
        )
        for n in ("features", "contracts")
    }
    put(
        ART / "feature_freeze.json",
        {"files": sources, "data": canonical_sha256(freeze)},
    )
    blocks = {b["id"]: b for b in catalog["blocks"]}
    completed = 0
    for q in queries(catalog, pilot=False):
        if stopped or time.perf_counter() >= deadline:
            return {"status": "PAUSED_RESUMABLE", "feature_pools": completed}
        path = ART / "features" / (key(q) + ".json")
        if not load_json(ART / "parents" / key(q, parent=True) / "result.json")[
            "qualified"
        ]:
            continue
        if not path.exists():
            parent, data = parent_for(q), data_for(q)
            b = blocks[q["block"]]
            put(
                path,
                {
                    "query": q,
                    "features": compute(
                        q,
                        b["members"][0],
                        b["members"][1:],
                        parent,
                        {name: data[name] for name in ("a_qual", "b_train")},
                    ),
                },
            )
        completed += 1
    return put(
        ART / "features_completed.json",
        {"status": "COMPLETE", "feature_pools": completed},
    )

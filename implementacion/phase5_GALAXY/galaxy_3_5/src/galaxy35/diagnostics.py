"""Outcome-blind pilot panel: causal state intervention and return-to-A clones."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from neurodev_galaxy2.contracts import canonical_sha256
from neurodev_galaxy2.durability import derived_seed, load_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.twins import module_sha256
from torch.nn import functional as F

from .catalog import context_key, queries, seeds
from .common import ROOT, initialize, put, verify_freeze
from .experiment import data_for
from .training import fit, measure, restore_model


@torch.inference_mode()
def state_panel(model, panel, *, seed, permutations=8):
    if not isinstance(permutations, int) or not 1 <= permutations <= 8:
        raise ValueError("permutation budget must be between one and eight")
    if not panel.mechanism.episodic:
        return {"available": False, "reason": "not_an_episodic_panel"}
    before = module_sha256(model)
    modes = {name: m.training for name, m in model.named_modules()}
    model.eval()
    try:
        x, labels, _ = panel.device_tensors(next(model.parameters()).device)
        x, labels = x.reshape(-1, 2, 8, 48), labels.reshape(-1, 2)
        first, state, writes = model(x[:, 0], {})
        observed = sorted({key.split("/")[0] for key in state})

        def evaluate(candidate_state):
            second, _, _ = model(x[:, 1], candidate_state)
            logits, target = (
                torch.stack((first, second), 1).flatten(0, 1),
                labels.flatten(),
            )
            return {
                "all_accuracy": float((logits.argmax(-1) == target).float().mean()),
                "second_accuracy": float(
                    (second.argmax(-1) == labels[:, 1]).float().mean()
                ),
                "second_loss": float(F.cross_entropy(second, labels[:, 1])),
            }

        natural = evaluate(state)
        result = {
            "available": bool(observed),
            "state_namespaces": observed,
            "first_writes": writes,
            "reason": None if observed else "no_committed_state_at_checkpoint",
            "natural": natural,
            "interventions": {},
            "evaluations": 1,
            "panel_hash": panel.sha256,
        }
        targets = [(name, [name]) for name in observed]
        if len(observed) == 2:
            targets.append(("BOTH", observed))
        for name, slots in targets:
            keys = [k for k in state if k.split("/")[0] in slots]
            reset_state = {
                k: torch.zeros_like(v) if k in keys else v for k, v in state.items()
            }
            reset = evaluate(reset_state)
            permuted = []
            for i in range(permutations):
                generator = torch.Generator().manual_seed(
                    derived_seed(seed, "memory", name, i)
                )
                order = torch.randperm(len(x), generator=generator).to(x.device)
                changed = {k: v[order] if k in keys else v for k, v in state.items()}
                permuted.append(evaluate(changed))
            result["interventions"][name] = {
                "reset": reset,
                "permuted": permuted,
                "natural_minus_reset_second_accuracy": natural["second_accuracy"]
                - reset["second_accuracy"],
                "natural_minus_mean_permuted_second_accuracy": natural[
                    "second_accuracy"
                ]
                - sum(r["second_accuracy"] for r in permuted) / permutations,
            }
            result["evaluations"] += 1 + permutations
        return result
    finally:
        for name, module in model.named_modules():
            module.training = modes[name]
        if module_sha256(model) != before:
            raise AssertionError("memory intervention mutated original")


def panel_queries(catalog):
    return [
        q
        for q in queries(catalog)
        if "EPISODIC" in q["mechanism"] and q["init"] == 0 and q["data_replica"] == 0
    ]


def job(payload):
    q, output, arm = payload
    initialize()
    output = Path(output)
    directory = output / "diagnostics" / context_key(q) / arm
    with worker_lock(directory / ".lock"):
        path = directory / "result.json"
        if path.exists():
            return load_json(path)
        data = data_for(q)
        checkpoint = output / "contexts" / context_key(q) / arm / "horizon_256.json"
        if not checkpoint.exists():
            return put(
                path,
                {
                    "query": q,
                    "arm": arm,
                    "available": False,
                    "reason": "failed_before_horizon",
                },
            )
        model, saved = restore_model(checkpoint)
        before = module_sha256(model)
        original_A = measure(model, data["a_eval"], torch.device("cpu"))
        original_B = measure(model, data["b_eval"], torch.device("cpu"))
        memory = state_panel(model, data["b_eval"], seed=seeds(q)["schedule"])
        ablations = {}
        for slot in model.slots:
            clone = copy.deepcopy(model)
            with torch.no_grad():
                clone.gates[slot].zero_()
            ablations[slot] = {
                "A": measure(clone, data["a_eval"], torch.device("cpu")),
                "B": measure(clone, data["b_eval"], torch.device("cpu")),
            }
        returning = copy.deepcopy(model)
        training = fit(
            returning,
            data["a_train"],
            data["a_qual"],
            updates=128,
            seed=derived_seed(seeds(q)["schedule"], "return_A"),
            directory=directory / "return",
            horizons=[64, 128],
            outer_panels={"A": data["a_eval"], "B": data["b_eval"]},
        )
        if module_sha256(model) != before:
            raise AssertionError("return training mutated donor")
        return put(
            path,
            {
                "query": q,
                "arm": arm,
                "available": True,
                "checkpoint_identity": canonical_sha256(saved["identity"]),
                "start_A": original_A,
                "start_B": original_B,
                "memory": memory,
                "module_ablation": ablations,
                "return_A": training,
                "donor_unchanged": True,
            },
        )


def prepare(output, catalog):
    verify_freeze(output)
    load_json(output / "completed.json")
    if catalog["cohort"] != "pilot":
        raise ValueError("pilot diagnostics only; register other partitions separately")
    rows = panel_queries(catalog)
    if len(rows) != 24:
        raise ValueError("fixed pilot diagnostic panel changed")
    files = [Path(__file__), ROOT / "PILOT_DIAGNOSTICS_PROTOCOL.md"]
    put(
        output / "diagnostics/freeze.json",
        {
            "files": {str(p): file_sha256(p) for p in files},
            "queries": rows,
            "horizon": 256,
            "permutations": 8,
            "return_updates": 128,
            "data_freeze": file_sha256(output / "freeze.json"),
        },
    )
    return [
        (q, str(output), arm)
        for q in rows
        for arm in [
            "NOOP",
            "P",
            *[f"Q{i}" for i in range(4)],
            *[f"PQ{i}" for i in range(4)],
        ]
    ]

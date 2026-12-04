"""Outcome-blind temporal panel: memory use is distinct from accuracy and retention."""

from __future__ import annotations

import time

import numpy as np
import torch
from galaxy35.experiment import data_for
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.twins import module_sha256

from .catalog import key, queries
from .common import ART, ROOT, put, verify_freeze
from .runtime import empty_state, restore_model, state_bytes


def selected_queries(catalog):
    rows = queries(catalog)
    selected = []
    for block in catalog["blocks"]:
        index = next(
            i for i, r in enumerate(block["members"][1:]) if r["category"] == "temporal"
        )
        for q in rows:
            if (
                q["block"] == block["id"]
                and q["data_replica"] == 2
                and q["init"] == 0
                and q["insertion"] == "PRE_BODY"
                and "EPISODIC" in q["mechanism"]
            ):
                selected.append((q, index))
    if len(selected) != 36:
        raise ValueError("diagnostic panel must contain 36 preregistered pairs")
    return selected


@torch.inference_mode()
def measure_state(model, panel, seed):
    before = module_sha256(model)
    tokens, labels, _ = panel.device_tensors(torch.device("cpu"))
    x, y = tokens.reshape(-1, 2, 8, 48), labels.reshape(-1, 2)
    first, state, writes_first = model(x[:, 0], empty_state())
    natural, next_state, writes_second = model(x[:, 1], state)
    reset = model(x[:, 1], empty_state())[0]
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(x), generator=generator)
    permuted_state = {
        channel: {k: v[order] for k, v in values.items()}
        for channel, values in state.items()
    }
    permuted = model(x[:, 1], permuted_state)[0]
    accuracy = lambda logits, target: float(
        (logits.argmax(-1) == target).float().mean()
    )
    if module_sha256(model) != before:
        raise AssertionError("diagnostic changed donor")
    return {
        "episodes": len(x),
        "first_accuracy": accuracy(first, y[:, 0]),
        "second_natural_accuracy": accuracy(natural, y[:, 1]),
        "second_reset_accuracy": accuracy(reset, y[:, 1]),
        "second_permuted_accuracy": accuracy(permuted, y[:, 1]),
        "natural_minus_reset_accuracy": accuracy(natural, y[:, 1])
        - accuracy(reset, y[:, 1]),
        "natural_minus_permuted_accuracy": accuracy(natural, y[:, 1])
        - accuracy(permuted, y[:, 1]),
        "logit_rms_natural_reset": float((natural - reset).square().mean().sqrt()),
        "logit_rms_natural_permuted": float(
            (natural - permuted).square().mean().sqrt()
        ),
        "first_state_bytes": state_bytes(state),
        "second_state_bytes": state_bytes(next_state),
        "first_writes_total": writes_first,
        "second_writes_total": writes_second,
        "gates": {k: float(v.tanh()) for k, v in model.gates.items()},
        "donor_unchanged": True,
    }


def run(catalog):
    load_json(ART / "completed.json")
    directory = ART / "diagnostics"
    directory.mkdir(exist_ok=True)
    path = ROOT / "src/galaxy35r1/diagnostics.py"
    put(
        directory / "freeze.json",
        {
            "files": {str(path): file_sha256(path)},
            "data_freeze": file_sha256(ART / "data_freeze.json"),
        },
    )
    verify_freeze(directory / "freeze.json")
    rows = []
    for q, index in selected_queries(catalog):
        output = directory / (key(q) + ".json")
        if output.exists():
            rows.append(load_json(output))
            continue
        start = time.perf_counter()
        model, saved = restore_model(
            ART / "contexts" / key(q) / f"PQ{index}" / "horizon_256.json"
        )
        panel = data_for(q)["b_eval"]
        row = {
            "query": q,
            "Q_index": index,
            "checkpoint_hash": saved["horizons"]["256"]["model_sha256"],
            "measurements": measure_state(
                model,
                panel,
                derived_seed("R1_STATE_PANEL", q["block"], "shared_permutation"),
            ),
            "seconds": time.perf_counter() - start,
        }
        rows.append(put(output, row))
    summary = {}
    for policy in ("strict", "private"):
        sub = [r["measurements"] for r in rows if r["query"]["policy"] == policy]
        summary[policy] = {
            name: float(np.mean([r[name] for r in sub]))
            for name in (
                "second_natural_accuracy",
                "second_reset_accuracy",
                "second_permuted_accuracy",
                "natural_minus_reset_accuracy",
                "natural_minus_permuted_accuracy",
                "logit_rms_natural_reset",
            )
        }
        summary[policy]["causally_state_sensitive_cases"] = sum(
            r["logit_rms_natural_reset"] > 1e-6 for r in sub
        )
        summary[policy]["cases"] = len(sub)
    return put(
        directory / "results.json",
        {
            "status": "COMPLETE",
            "panel_size": len(rows),
            "outcome_blind_selection": True,
            "retention_measured": False,
            "summary": summary,
            "rows": rows,
        },
    )

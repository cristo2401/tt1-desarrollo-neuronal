"""Predeclared episodic state interventions; no fitting or architecture selection."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from galaxy35.training import measure
from neurodev_galaxy2.durability import load_json, worker_lock
from neurodev_galaxy2.provenance import file_sha256
from torch.nn import functional as F

from .catalog import key, queries
from .common import ART, initialize_worker, put, session, verify_freeze
from .experiment import data_for
from .runtime import restore_model


def intervene(state, target, permutation=None):
    prefixes = ("P/", "Q/") if target == "BOTH" else (target + "/",)
    return {
        channel: {
            k: (v[permutation] if k.startswith(prefixes) else v)
            for k, v in entries.items()
            if permutation is not None or not k.startswith(prefixes)
        }
        for channel, entries in state.items()
    }


@torch.inference_mode()
def episode_measure(model, panel, target=None, permutation=None):
    x, y, _ = panel.device_tensors(torch.device("cpu"))
    x, y = x.reshape(-1, 2, 8, 48), y.reshape(-1, 2)
    first, state, _ = model(x[:, 0], {})
    available = target is None or (
        all(
            any(
                k.startswith(prefix + "/")
                for entries in state.values()
                for k in entries
            )
            for prefix in (("P", "Q") if target == "BOTH" else (target,))
        )
    )
    if not available:
        return {"available": False, "reason": "target_has_no_episode_state"}
    if target is not None:
        state = intervene(state, target, permutation)
    last, _, _ = model(x[:, 1], state)
    logits = torch.stack((first, last), 1).flatten(0, 1)
    return {
        "available": True,
        "accuracy_all_calls": float((logits.argmax(-1) == y.flatten()).float().mean()),
        "accuracy_target_call": float((last.argmax(-1) == y[:, 1]).float().mean()),
        "loss_target_call": float(F.cross_entropy(last, y[:, 1])),
    }


def run(deadline):
    verify_freeze()
    if not (ART / "pilot_completed.json").exists():
        raise RuntimeError("finish pilot before state diagnostics")
    catalog = load_json(ART / "catalog.json")
    # Metadata-only rule: one episodic context per each of the 18 pilot strata.
    chosen = {}
    for q in queries(catalog):
        if "EPISODIC" in q["mechanism"]:
            chosen.setdefault(q["block"], q)
    put(
        ART / "diagnostic_design.json",
        {
            "queries": list(chosen.values()),
            "arms": ["P", "PQ0", "PQ1", "PQ2", "PQ3"],
            "selection": "first_episode_stream0_init0_PRE_BODY_per_pilot_block",
            "permutations": 8,
            "updates": 0,
            "source_sha256": file_sha256(Path(__file__)),
        },
    )
    records = []
    for q in chosen.values():
        if time.perf_counter() >= deadline:
            return {"status": "PAUSED_RESUMABLE"}
        panel = data_for(q)["b_eval"]
        for arm in ("P", "PQ0", "PQ1", "PQ2", "PQ3"):
            path = ART / "diagnostics" / (key(q) + "__" + arm + ".json")
            if path.exists():
                records.append(load_json(path))
                continue
            source = ART / "contexts" / key(q) / arm
            result = load_json(source / "result.json")
            if result["failure"]:
                row = {"query": q, "arm": arm, "failure": result["failure"]}
            else:
                model, saved = restore_model(source / "horizon_256.json")
                if saved["update"] != 256:
                    raise ValueError("wrong diagnostic horizon")
                natural = episode_measure(model, panel)
                intervention = {}
                for target in ("P", "Q", "BOTH"):
                    values = [episode_measure(model, panel, target)]
                    for seed in range(8):
                        permutation = torch.randperm(
                            len(panel) // 2,
                            generator=torch.Generator().manual_seed(352016 + seed),
                        )
                        values.append(
                            episode_measure(model, panel, target, permutation)
                        )
                    intervention[target] = values
                # Independently verify episode handling against the training evaluator.
                if (
                    natural["accuracy_all_calls"]
                    != measure(model, panel, torch.device("cpu"))["accuracy"]
                ):
                    raise AssertionError("diagnostic/training episode mismatch")
                row = {
                    "query": q,
                    "arm": arm,
                    "failure": None,
                    "natural": natural,
                    "interventions": intervention,
                }
            put(path, row)
            records.append(row)
    effects = {}
    for target in ("P", "Q", "BOTH"):
        subset = [
            r
            for r in records
            if r["failure"] is None and r["interventions"][target][0]["available"]
        ]
        effects[target] = {
            "available_arms": len(subset),
            "reset_accuracy_target_drop": None
            if not subset
            else sum(
                r["natural"]["accuracy_target_call"]
                - r["interventions"][target][0]["accuracy_target_call"]
                for r in subset
            )
            / len(subset),
            "permutation_accuracy_target_drop": None
            if not subset
            else sum(
                r["natural"]["accuracy_target_call"]
                - sum(v["accuracy_target_call"] for v in r["interventions"][target][1:])
                / 8
                for r in subset
            )
            / len(subset),
        }
    return put(
        ART / "state_diagnostics.json",
        {
            "status": "COMPLETE",
            "arms": len(records),
            "effects": effects,
            "descriptive_not_confirmatory": True,
            "weights_changed": False,
            "recovery_tested": False,
            "retention_is_not_state_causality": True,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    initialize_worker("cpu")
    with (
        worker_lock(ART / ".pipeline.lock"),
        session("state_diagnostics", args.max_seconds) as deadline,
    ):
        print(run(deadline))

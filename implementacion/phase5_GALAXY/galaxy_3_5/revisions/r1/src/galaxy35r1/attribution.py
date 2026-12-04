"""Postregistered, inference-only attribution on the unchanged 36-pair panel."""

from __future__ import annotations

import json

import numpy as np
import torch
from galaxy35.common import initialize
from galaxy35.experiment import data_for
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.twins import module_sha256

from .catalog import key
from .common import ART, ROOT, put, verify_freeze
from .diagnostics import selected_queries
from .runtime import restore_model


def intervene(state, slot, order=None):
    if slot not in ("P", "Q"):
        raise ValueError("unknown slot")
    result = {}
    for channel, values in state.items():
        result[channel] = {}
        for name, value in values.items():
            if name.startswith(slot + "/"):
                if order is not None:
                    result[channel][name] = value[order]
            else:
                result[channel][name] = value
    return result


@torch.inference_mode()
def run(catalog):
    initialize()
    directory = ART / "state_attribution"
    directory.mkdir(exist_ok=True)
    paths = [ROOT / "ATTRIBUTION_NOTE.md", ROOT / "src/galaxy35r1/attribution.py"]
    put(
        directory / "freeze.json",
        {
            "files": {str(p): file_sha256(p) for p in paths},
            "main_analysis_seen": file_sha256(ART / "analysis.json"),
            "learning_results_seen": file_sha256(ART / "learning/results.json"),
            "postregistered": True,
            "new_fits": 0,
        },
    )
    verify_freeze(directory / "freeze.json")
    rows = []
    for q, index in selected_queries(catalog):
        target = directory / (key(q) + ".json")
        if target.exists():
            rows.append(load_json(target))
            continue
        model, _ = restore_model(
            ART / "contexts" / key(q) / f"PQ{index}" / "horizon_256.json"
        )
        before = module_sha256(model)
        x, y, _ = data_for(q)["b_eval"].device_tensors(torch.device("cpu"))
        x, y = x.reshape(-1, 2, 8, 48), y.reshape(-1, 2)
        _, state, _ = model(x[:, 0], {})
        saved_state = {
            ch: {k: v.clone() for k, v in values.items()}
            for ch, values in state.items()
        }
        natural = model(x[:, 1], state)[0]
        accuracy = float((natural.argmax(-1) == y[:, 1]).float().mean())
        rng = torch.Generator().manual_seed(
            derived_seed("R1_STATE_ATTRIBUTION", q["block"])
        )
        order = torch.randperm(len(x), generator=rng)
        measures = {}
        for slot in ("P", "Q"):
            for mode in ("reset", "permuted"):
                logits = model(
                    x[:, 1],
                    intervene(state, slot, order if mode == "permuted" else None),
                )[0]
                measures[slot + "_" + mode] = {
                    "accuracy": float((logits.argmax(-1) == y[:, 1]).float().mean()),
                    "natural_minus_intervened": accuracy
                    - float((logits.argmax(-1) == y[:, 1]).float().mean()),
                    "logit_rms": float((natural - logits).square().mean().sqrt()),
                }
        if before != module_sha256(model) or any(
            not torch.equal(v, state[ch][name])
            for ch, values in saved_state.items()
            for name, v in values.items()
        ):
            raise AssertionError("state intervention mutated donor")
        rows.append(
            put(
                target,
                {
                    "query": q,
                    "Q_index": index,
                    "natural_accuracy": accuracy,
                    "interventions": measures,
                    "donor_unchanged": True,
                },
            )
        )
    summary = {}
    for policy in ("strict", "private"):
        part = [r for r in rows if r["query"]["policy"] == policy]
        summary[policy] = {
            name: {
                "mean_natural_minus_intervened": float(
                    np.mean(
                        [
                            r["interventions"][name]["natural_minus_intervened"]
                            for r in part
                        ]
                    )
                ),
                "causally_active_cases": sum(
                    r["interventions"][name]["logit_rms"] > 1e-6 for r in part
                ),
                "cases": len(part),
            }
            for name in ("P_reset", "Q_reset", "P_permuted", "Q_permuted")
        }
    return put(
        directory / "results.json",
        {
            "postregistered_exploratory": True,
            "new_fits": 0,
            "summary": summary,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    print(json.dumps(run(load_json(ART / "catalog.json"))))

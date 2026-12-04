"""Post-run cost bookkeeping and common-input task agreement; not efficacy tuning."""

from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from neurodev_galaxy2.durability import derived_seed, load_json
from neurodev_galaxy2.provenance import file_sha256

from galaxy3.catalog import queries
from galaxy3.common import ART, assert_freeze, initialize, parent_key, put, query_key
from galaxy3.learning import predict
from galaxy3.models import load_predictor
from galaxy3.trials import data_for, trial_seeds


def main():
    initialize()
    assert_freeze("reserved")
    path = ART / "diagnostics/operational_costs.json"
    if path.exists():
        print(load_json(path))
        return
    names = load_json(ART / "learning/feature_contract.json")["names"]
    predictions = load_json(ART / "reserved/predictions.json")["rows"]
    features = {
        query_key(p["query"]): load_json(
            ART / "reserved/features" / (query_key(p["query"]) + ".json")
        )
        for p in predictions
    }
    x = np.array(
        [[features[query_key(p["query"])]["features"][k] for k in names] for p in predictions]
    )
    times = {}
    for label in ("learned", "baseline"):
        members = load_predictor(ART / "learning" / label / "model.json")
        predict(members, x[:1])
        seconds = []
        for _ in range(3):
            start = time.perf_counter()
            for row in x:
                predict(members, row[None, :])
            seconds.append(time.perf_counter() - start)
        times[label] = {
            "sequential_768_query_seconds": seconds,
            "measured_after_campaign": True,
            "excludes_feature_extraction": True,
        }
    by_group = defaultdict(list)
    for p in predictions:
        by_group[parent_key(p["query"])].append(query_key(p["query"]))
    costs = defaultdict(lambda: defaultdict(float))
    for choice in load_json(ART / "reserved/choices.json")["choices"]:
        policy, group = choice["policy"], choice["group"]
        reference = load_json(ART / "reserved/references" / group / "result.json")
        costs[policy]["NOOP_acquisition_seconds"] += reference["acquisition"][
            "seconds_this_invocation"
        ]
        for key in choice["revealed"]:
            r = load_json(ART / "reserved/contexts" / key / "result.json")
            assert "CANDIDATE" in r["arms"]
            costs[policy]["candidate_acquisition_seconds"] += r["arms"]["CANDIDATE"]["acquisition"][
                "seconds_this_invocation"
            ]
        if policy in ("learned", "baseline", "conservative"):
            costs[policy]["full_probe_pipeline_seconds"] += sum(
                features[k]["seconds"] for k in by_group[group]
            )
    agreement = defaultdict(list)
    unique = {parent_key(q): q for q in queries(load_json(ART / "catalog.json"), "ambiguity")}
    for q in unique.values():
        data = data_for(q)
        rng = torch.Generator().manual_seed(derived_seed(trial_seeds(q)["data"], "teacher"))
        a, b = torch.randn(2, 47, generator=rng)
        a /= a.norm()
        b -= (a @ b) * a
        b /= b.norm()
        level = q["mechanism"].split("_")[1]
        teacher = a if level == "SAME" else (a + b) / 2**0.5 if level == "PARTIAL" else b
        inputs = data["a_eval"].tokens[..., :47].mean(1)
        agreement[q["mechanism"]].append(
            float(((inputs @ a > 0) == (inputs @ teacher > 0)).float().mean())
        )
    result = {
        "inference_benchmark": times,
        "realized_policy_acquisition_and_probe_seconds": dict(costs),
        "exclude_pretraining_and_repair_return_from_online_acquisition": True,
        "probe_cost_for_constant_baseline_avoidable": True,
        "common_NOOP_for_conservative_can_be_skipped_when_always_abstaining": True,
        "final_predictor_fit_seconds_not_logged": True,
        "full_equal_total_compute_comparison_not_performed": True,
        "common_input_label_agreement": {k: float(np.mean(v)) for k, v in agreement.items()},
        "code_sha256": file_sha256(Path(__file__)),
    }
    print(put(path, result))


if __name__ == "__main__":
    main()

"""Read-only post-hoc synthesis of completed R1.3-P1 evidence; never trains.

This does not change the frozen analysis, selection rule, or scientific gates.
Context intervals are exploratory 95% hierarchical bootstrap intervals, NOT
the prespecified multiplicity-adjusted stationary contrasts. Context receivers
are averaged within a search lineage before any bootstrap.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from neurodev_galaxy2.analysis import _load_run
from neurodev_galaxy2.durability import load_json, save_json
from neurodev_galaxy2.provenance import file_sha256
from neurodev_galaxy2.revision13 import jobs, lineage_config, read_config, validate_run


def describe(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(x):
        return {"n": 0, "mean": None}
    assert np.isfinite(x).all()
    return {
        "n": len(x), "mean": float(x.mean()), "median": float(np.median(x)),
        "min": float(x.min()), "max": float(x.max()),
        "positive": int((x > 0).sum()), "zero": int((x == 0).sum()),
        "negative": int((x < 0).sum()),
    }


def grouped(rows, group, metrics):
    return {
        name: {key: describe(r[key] for r in rows if r[group] == name) for key in metrics}
        for name in sorted({r[group] for r in rows})
    }


def interval(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row["mechanism"]].append(row[key])
    x = np.asarray([groups[k] for k in sorted(groups)], dtype=float)
    assert x.shape == (12, 4)
    rng = np.random.default_rng(20261015)
    mechanisms = rng.integers(12, size=(20000, 12))
    seeds = rng.integers(4, size=(20000, 12, 4))
    means = x[mechanisms[:, :, None], seeds].mean(axis=(1, 2))
    return {**describe(x.ravel()), "exploratory_unadjusted_95_interval":
            np.quantile(means, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    campaign = root / "artifacts/r1_3_discovery_p1"
    assert not args.output.resolve().is_relative_to(campaign.resolve())
    inputs = {}

    def record(path):
        inputs[str(path.relative_to(root))] = file_sha256(path)

    def read(path):
        record(path)
        return load_json(path)

    config_path = root / "configs/discovery_r1_3_p1.json"
    record(config_path)
    protocol = read_config(config_path)
    for name in ("source_freeze.json", "analysis_freeze.json"):
        frozen = read(campaign / name)
        for relative, digest in frozen["files"].items():
            assert file_sha256(root / relative) == digest, relative
            inputs[relative] = digest
    pipeline = read(campaign / "pipeline_status.json")
    assert pipeline["status"] == "COMPLETE_REQUIRES_SCIENTIFIC_REVIEW"
    stationary = read(campaign / "stationary_analysis.json")
    run_rows, failures = [], []
    raw_runs = {}
    totals = Counter()
    expected = {lineage_config(protocol, job).to_dict()["seed"] for job in jobs(protocol)}
    expected_matrix = {
        (m, method, lineage_config(protocol, (m, method, replica)).seed)
        for m, method, replica in jobs(protocol)
    }
    for path in sorted((campaign / "runs").glob("*/run.json")):
        record(path)
        run = validate_run(path, protocol=protocol)
        score = _load_run(path)  # verifies atlas, flags, declared champion and frozen metrics
        config = run["config"]
        raw_runs[path.parent.name] = run
        champ = next(c for c in run["candidates"] if c["canonical_program_sha256"] ==
                     run["static_control_champion_sha256"])
        assert config["seed"] in expected and run["frozen_champion_usable"]
        f, controls = champ["frozen"], champ["static_controls"]
        row = {
            "lineage": path.parent.name, "mechanism": config["mechanism"],
            "family": config["mechanism"].split("_")[0], "method": config["method"],
            "seed": config["seed"], "program": champ["canonical_program_sha256"],
            "frozen_delta": f["frozen_delta"], "qd_score": score.qd_score,
            "coverage": score.coverage, "parameters": f["active_parameters"],
            "macs": f["forward_macs_per_example"], "state_bytes": f["state_bytes_per_example"],
            "resource_match": controls["resource_match"],
        }
        for control in ("parameter_matched", "compute_matched"):
            ref = controls[control]
            row[control] = None if ref is None else f["frozen_delta"] - ref["metrics"]["frozen_delta"]
        run_rows.append(row)
        for key in ("attempted_proposals", "safe_unique_short", "medium_evaluated",
                    "medium_successful", "long_evaluated", "long_successful", "runtime_failures"):
            totals[key] += run[key]
        for failure in run["numerical_failures"]:
            failures.append({"lineage": path.parent.name, "method": config["method"], **failure})
    assert len(run_rows) == 288
    assert {(r["mechanism"], r["method"], r["seed"]) for r in run_rows} == expected_matrix
    assert set(stationary["run_sha256s"]) == {r["run_sha256"] for r in raw_runs.values()}
    run_by_name = {r["lineage"]: r for r in run_rows}
    for method, summary in stationary["method_summaries"].items():
        rows = [r for r in run_rows if r["method"] == method]
        for key in ("frozen_delta", "qd_score", "coverage"):
            original_key = "mean_champion_frozen_delta" if key == "frozen_delta" else "mean_" + key
            assert np.isclose(describe(r[key] for r in rows)["mean"], summary[original_key], atol=1e-14)

    memory_summary = read(campaign / "postfreeze/state/summary.json")
    memory = []
    for row in memory_summary["lineages"]:
        path = campaign / "postfreeze/state" / row["lineage"] / "result.json"
        result = read(path)
        assert result["identity"]["run_sha256"] == raw_runs[row["lineage"]]["run_sha256"]
        assert result["program_sha256"] == run_by_name[row["lineage"]]["program"]
        replicas = result["training_replicates"]
        assert len(replicas) == 8
        for replica in replicas:
            assert replica["noop"]["natural_minus_reset"] == replica["noop"]["natural_minus_permuted"] == 0
            assert replica["noop"]["reset_max_logit_change"] == 0
        measured = {k: float(np.mean([r["candidate"][k] for r in replicas])) for k in (
            "first_call_accuracy", "second_call_accuracy", "overall_accuracy",
            "second_call_reset_accuracy", "second_call_permuted_accuracy",
            "natural_minus_reset", "natural_minus_permuted", "state_slots_returned",
            "reset_max_logit_change")}
        for key, value in result["lineage_summary"].items():
            assert row[key] == value
        memory.append({**row, **measured,
                       "state_bytes": run_by_name[row["lineage"]]["state_bytes"],
                       "noop_second_call_accuracy": float(np.mean([r["noop"]["second_call_accuracy"] for r in replicas])),
                       "program": result["program_sha256"], "genome": result["genome"]})
    assert len(memory) == 72

    context_summary = read(campaign / "postfreeze/contexts/summary.json")
    contexts = []
    for source in context_summary["sources"]:
        name = source["lineage"]
        assert source["run_sha256"] == raw_runs[name]["run_sha256"]
        for width, insertion in protocol["postfreeze"]["receivers"]:
            path = campaign / "postfreeze/contexts" / name / f"{width}_{insertion}" / "result.json"
            result = read(path)
            c, n = (result["branches"][k] for k in ("CANDIDATE", "NOOP"))
            assert result["identity"]["program"] == source["program_sha256"]
            assert result["anchor_mechanism"] != result["identity"]["mechanism"]
            assert c["anchor_before_B"] == n["anchor_before_B"]
            assert any(r["identity"] == result["identity"] and r["effects"] == result["effects"]
                       for r in context_summary["results"])
            before = c["anchor_before_B"]
            row = {"lineage": name, "mechanism": result["identity"]["mechanism"],
                   "anchor": result["anchor_mechanism"], "receiver": f"{width}_{insertion}",
                   **result["effects"], "anchor_before": before,
                   "scratch_auc": result["scratch_A"]["auc"],
                   "scratch_endpoint": result["scratch_A"]["curve"][-1]}
            for label, branch in (("candidate", c), ("noop", n)):
                for k in ("anchor_after_B", "forgetting_A", "frozen_B", "measured_lesion_damage", "lesion_after"):
                    row[f"{label}_{k}"] = branch[k]
                for stage in ("acquisition", "return_A", "lesion_repair"):
                    row[f"{label}_{stage}_auc"] = branch[stage]["auc"]
                    row[f"{label}_{stage}_endpoint"] = branch[stage]["curve"][-1]
                row[f"{label}_restored_anchor_at_endpoint"] = int(branch["return_A"]["curve"][-1] >= before)
                row[f"{label}_repair_restored_prelesion_at_endpoint"] = int(branch["lesion_repair"]["curve"][-1] >= branch["lesion_before"])
            row.update({
                "lesion_repair_auc_delta": c["lesion_repair"]["auc"] - n["lesion_repair"]["auc"],
                "lesion_repair_endpoint_delta": c["lesion_repair"]["curve"][-1] - n["lesion_repair"]["curve"][-1],
                "return_A_endpoint_delta": c["return_A"]["curve"][-1] - n["return_A"]["curve"][-1],
                "return_A_vs_scratch_endpoint": c["return_A"]["curve"][-1] - result["scratch_A"]["curve"][-1],
                "noop_vs_candidate_scratch_auc": n["return_A"]["auc"] - result["scratch_A"]["auc"],
            })
            contexts.append(row)
    assert len(contexts) == 144
    context_metrics = [k for k, v in contexts[0].items() if isinstance(v, (int, float))]
    context_lineages = []
    for name in sorted({r["lineage"] for r in contexts}):
        rows = [r for r in contexts if r["lineage"] == name]
        assert len(rows) == 3 and len({r["anchor"] for r in rows}) == 1
        context_lineages.append({"lineage": name, "mechanism": rows[0]["mechanism"],
                                 "anchor": rows[0]["anchor"],
                                 **{k: float(np.mean([r[k] for r in rows])) for k in context_metrics}})
    assert len(context_lineages) == 48
    summary_keys = ["frozen_delta", "parameter_matched", "compute_matched", "qd_score", "coverage", "parameters", "state_bytes"]
    memory_keys = ["state_bytes", "state_slots_returned", "natural_minus_reset", "natural_minus_permuted",
                   "first_call_accuracy", "second_call_accuracy", "second_call_candidate_minus_noop", "noop_second_call_accuracy"]
    output = {
        "schema": "phase5-galaxy2-r13-p1-posthoc-interpretation-v1",
        "status": "SCIENTIFIC_REVIEW_NOT_GATE_PASS", "training_performed": False,
        "confirmatory_claims_allowed": False, "galaxy2_advance_allowed": False,
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "inputs_sha256": inputs, "original_pipeline_status": pipeline,
        "prespecified_stationary_comparisons": stationary["primary_comparisons"],
        "stationary_by_method": grouped(run_rows, "method", summary_keys),
        "stationary_by_mechanism_method": {
            m: grouped([r for r in run_rows if r["method"] == m], "mechanism", summary_keys)
            for m in sorted({r["method"] for r in run_rows})},
        "stationary_rows": run_rows, "funnel_totals": dict(totals),
        "numerical_failures_by_stage": dict(Counter(f["stage"] for f in failures)),
        "numerical_failures_by_method": dict(Counter(f["method"] for f in failures)),
        "numerical_failures_by_branch": dict(Counter(f["branch"] for f in failures)),
        "numerical_failures_by_reason": dict(Counter(f["reason"] for f in failures)),
        "memory": {
            "lineages": memory, "noop_invariant_all_576_checkpoints": True,
            "by_method": grouped(memory, "method", memory_keys),
            "by_mechanism": grouped(memory, "mechanism", memory_keys),
            "all": {k: describe(r[k] for r in memory) for k in memory_keys},
        },
        "contexts": {
            "observations": contexts, "lineages": context_lineages,
            "unit": "SEARCH_LINEAGE_AVERAGED_OVER_THREE_RECEIVERS",
            "interval_caveat": "Exploratory, 95%, unadjusted, 20000 hierarchical resamples of 12 mechanisms and 4 seeds. No confirmatory decision.",
            "all": {k: interval(context_lineages, k) for k in context_metrics},
            "by_receiver": grouped(contexts, "receiver", context_metrics),
            "by_mechanism": grouped(context_lineages, "mechanism", context_metrics),
            "by_anchor": grouped(context_lineages, "anchor", context_metrics),
        },
    }
    save_json(args.output, output, exclusive=True)
    print(json.dumps({"output": str(args.output), "run_count": len(run_rows),
                      "memory_lineages": len(memory), "context_lineages": len(context_lineages),
                      "context_pairs": len(contexts), "frozen_sources_verified": True,
                      "numerical_failures": len(failures)}))


if __name__ == "__main__":
    main()

"""Auditable cost, memory and catalogue diagnostics; no model selection or new fits."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from neurodev_galaxy2.durability import load_json
from neurodev_galaxy2.provenance import file_sha256

from .catalog import context_key, queries
from .common import ROOT, put, verify_freeze
from .diagnostics import panel_queries
from .experiment import arm_specs


def verify_manifest(path):
    manifest = load_json(path)
    for filename, digest in manifest["files"].items():
        if file_sha256(Path(filename)) != digest:
            raise ValueError(f"frozen file changed: {filename}")
    return len(manifest["files"])


def report(output):
    verify_freeze(output)
    learning_files = verify_manifest(output / "learning/freeze.json")
    diagnostic_files = verify_manifest(output / "diagnostics/freeze.json")
    load_json(output / "diagnostics/completed.json")
    if (output / "gate_review.json").exists():
        return load_json(output / "gate_review.json")
    catalog = load_json(output / "catalog.json")
    all_arms, by_arm = [], defaultdict(list)
    for q in queries(catalog):
        block = next(b for b in catalog["blocks"] if b["id"] == q["block"])
        for arm in arm_specs(block)[0]:
            row = load_json(output / "contexts" / context_key(q) / arm / "result.json")
            all_arms.append(row)
    memory, returns, interventions = [], defaultdict(list), defaultdict(list)
    for q in panel_queries(catalog):
        for arm in [
            "NOOP",
            "P",
            *[f"Q{i}" for i in range(4)],
            *[f"PQ{i}" for i in range(4)],
        ]:
            row = load_json(
                output / "diagnostics" / context_key(q) / arm / "result.json"
            )
            if not row["available"]:
                continue
            memory.append(row["memory"])
            returns["A_start"].append(row["start_A"]["accuracy"])
            returns["B_start"].append(row["start_B"]["accuracy"])
            for step in (64, 128):
                for target in ("A", "B"):
                    returns[f"{target}_{step}"].append(
                        row["return_A"]["horizons"][str(step)]["outer"][target][
                            "accuracy"
                        ]
                    )
            for target, measured in row["memory"]["interventions"].items():
                interventions[target].append(measured)
            by_arm[
                "PQ" if arm.startswith("PQ") else "Q" if arm.startswith("Q") else arm
            ].append(row)
    pieces = [r for b in catalog["blocks"] for r in b["members"]]
    stateful = [r for r in pieces if r["stratum"] >= 2]
    writes = [
        r
        for r in stateful
        if any(g["kind"] == "WRITE_STATE" for g in r["genome"]["genes"])
    ]
    parents = [load_json(p) for p in sorted((output / "parents").glob("*/result.json"))]
    seconds = [r["training"]["seconds"] for r in all_arms if r["training"] is not None]
    wall = (output / "completed.json").stat().st_mtime - (
        output / "freeze.json"
    ).stat().st_mtime
    result = {
        "stage": "PILOT_GATE_REVIEW",
        "data_core_verified": True,
        "learning_files_verified": learning_files,
        "diagnostic_files_verified": diagnostic_files,
        "data_failure_count": sum(r["failure"] is not None for r in all_arms),
        "parents": len(parents),
        "qualification_minimum": min(r["qualification"]["accuracy"] for r in parents),
        "catalogue": {
            "roots": len(pieces),
            "blocks": len(catalog["blocks"]),
            "state_sensitive_under_injected_state": len(stateful),
            "with_WRITE_STATE": len(writes),
            "read_only_state_controls": len(stateful) - len(writes),
            "P_with_WRITE_STATE": sum(r["role"] == "P" for r in writes),
            "stratum_counts": dict(Counter(str(r["stratum"]) for r in pieces)),
        },
        "costs": {
            "arms": len(all_arms),
            "wall_seconds_with_12_CPU_workers": wall,
            "sum_arm_training_seconds": sum(seconds),
            "median_arm_training_seconds": statistics.median(seconds),
            "parent_training_seconds": sum(r["training"]["seconds"] for r in parents),
            "arm_updates": sum(
                r["training"]["updates"] for r in all_arms if r["training"]
            ),
            "return_trajectories": len(memory),
            "return_updates": 128 * len(memory),
            "state_panel_evaluations": sum(r["evaluations"] for r in memory),
            "files_bytes": sum(
                p.stat().st_size for p in output.rglob("*") if p.is_file()
            ),
        },
        "memory": {
            "evaluated_checkpoints": len(memory),
            "with_committed_state": sum(r["available"] for r in memory),
            "without_committed_state": sum(not r["available"] for r in memory),
            "interventions": {
                k: {
                    "cases": len(v),
                    "mean_natural_minus_reset_second_accuracy": float(
                        np.mean([r["natural_minus_reset_second_accuracy"] for r in v])
                    ),
                    "mean_natural_minus_permuted_second_accuracy": float(
                        np.mean(
                            [
                                r["natural_minus_mean_permuted_second_accuracy"]
                                for r in v
                            ]
                        )
                    ),
                    "max_absolute_reset_effect": max(
                        abs(r["natural_minus_reset_second_accuracy"]) for r in v
                    ),
                }
                for k, v in interventions.items()
            },
        },
        "return": {k: float(np.mean(v)) for k, v in returns.items()},
        "return_by_arm": {
            k: {
                "cases": len(v),
                "A_start": float(np.mean([r["start_A"]["accuracy"] for r in v])),
                "A_128": float(
                    np.mean(
                        [
                            r["return_A"]["horizons"]["128"]["outer"]["A"]["accuracy"]
                            for r in v
                        ]
                    )
                ),
                "B_start": float(np.mean([r["start_B"]["accuracy"] for r in v])),
                "B_128": float(
                    np.mean(
                        [
                            r["return_A"]["horizons"]["128"]["outer"]["B"]["accuracy"]
                            for r in v
                        ]
                    )
                ),
            }
            for k, v in by_arm.items()
        },
        "decision": {
            "relational_superiority_demonstrated": False,
            "main_budget_approved_after_pilot": False,
            "reserved_cohort_opened": False,
            "automatic_deployment_allowed": False,
            "reason": "stable acquisition opportunities exist; size baseline beats every pilot ensemble; audit catalogue memory and approve post-pilot budget before a new campaign",
        },
    }
    return put(output / "gate_review.json", result)


def main():
    import json

    print(json.dumps(report(ROOT / "artifacts/pilot")))


if __name__ == "__main__":
    main()
